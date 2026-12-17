"""Regularized within-substrate, cross-isoform contrasts for heavy-atom ranking."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from rdkit import Chem
from local_rank import features, mass, F, R, seeds
from tune_rank import blend, scores
from split import digest
from outer_folds import PUBLIC
from prepare import write

ROOT = Path("isoform")
MODELS = ROOT / "models"
REPORT = ROOT / "reports"
for directory in [MODELS, REPORT, ROOT / "work"]:
    directory.mkdir(parents=True, exist_ok=True)
ENZ = ("1A2", "2A6", "2B6", "2C8", "2C9", "2C19", "2D6", "2E1", "3A4")
IX = {name: i for i, name in enumerate(ENZ)}
E = len(ENZ)
STRENGTHS = (0.0, 0.25, 0.5, 1.0, 1.5)
TASKS = ("primary", "all")
ARMS = ["Pooled", "Matched", "Unpaired", "Shuffled", "Primary", "Union", "UnpairedCal"]


def keyname(s):
    return s.upper().strip().removeprefix("CYP")


def representation(s):
    g = features(s)
    m = Chem.MolFromSmiles(s)
    d = Chem.GetDistanceMatrix(m)
    atoms = list(m.GetAtoms())
    sets = [[a.GetAtomicNum() == z for a in atoms] for z in (7, 8, 16)]
    sets.extend(
        [
            [a.GetIsAromatic() for a in atoms],
            [a.GetFormalCharge() != 0 for a in atoms],
            [
                a.GetAtomicNum() == 7 and not a.GetIsAromatic() and a.GetFormalCharge() >= 0
                for a in atoms
            ],
        ]
    )
    props = []
    for mask in sets:
        if any(mask):
            vals = d[:, mask]
            props.extend([vals.min(1), vals.mean(1), np.exp(-vals / 3).sum(1)])
        else:
            props.extend([np.zeros(len(atoms))] * 3)
    x = np.column_stack([g["desc"], *props, g["env"][:, :768]]).astype("float64")
    idx = g["idx"]
    sizes = g["size"]
    v = np.zeros((len(sizes), x.shape[1]))
    np.add.at(v, idx, x - x.mean(0))
    v /= sizes[:, None]
    return dict(x=v.astype(np.float32), idx=idx, size=sizes)


def standardizer(rows, data):
    var = np.mean([np.mean(data[t["s"]]["x"].astype(float) ** 2, axis=0) for t in rows], axis=0)
    p = len(var) - 768
    scale = np.maximum(np.sqrt(var), 1.0e-5)
    scale[:p] *= np.sqrt(p / 0.65)
    scale[p:] *= np.sqrt(768 / 0.35)
    lim = np.r_[np.full(p, 4 * np.sqrt(0.65 / p)), np.full(768, 4 * np.sqrt(0.35 / 768))]
    return scale, lim


def transformed(g, sc):
    scale, lim = sc
    return np.clip(g["x"] / scale, -lim, lim)


def training_labels(t, src, g):
    d = src[t["s"]]
    out = []
    for r in t["records"]:
        en = r["en"]
        record = d[en]
        assert r["sites"] == record["sites"]
        idx = g["idx"]
        out.append((IX[en], set(idx[record["levels"][0]]), set(idx[r["sites"]])))
    return out


def make_pairs(rows, labels, offs, k, shuffle):
    rng = np.random.default_rng(20261215)
    pairs = []
    for z, t in enumerate(rows):
        rs = labels[z]
        if len(rs) < 2:
            continue
        ids = [r[0] for r in rs]
        if shuffle:
            rng.shuffle(ids)
        local = []
        for a, b in combinations(range(len(rs)), 2):
            u, v = rs[a][k], rs[b][k]
            items = []
            for i, j in combinations(sorted(u | v), 2):
                di = int(i in u) - int(i in v)
                dj = int(j in u) - int(j in v)
                if di == dj and di:
                    continue
                target = 0.5 if di == dj else float(di > dj)
                weight = 1.0 if abs(di - dj) == 2 else 0.25 if di != dj else 0.12
                items.append((offs[z] + i, offs[z] + j, ids[a], ids[b], target, weight))
            if items:
                norm = sum(item[-1] for item in items)
                local.append([(*it[:-1], it[-1] / max(1.0, norm)) for it in items])
        for block in local:
            pairs.extend([(*it[:-1], it[-1] / len(local)) for it in block])
    i, j, a, b, y, w = np.asarray(pairs).T
    return i.astype(int), j.astype(int), a.astype(int), b.astype(int), y, w / w.sum()


def solve(X, loss, penalty):
    def fun(vec):
        W = vec.reshape(X.shape[1], E)
        value, dz = loss(X @ W)
        return value + penalty / 2 * (vec @ vec), (X.T @ dz).ravel() + penalty * vec

    result = minimize(
        fun,
        np.zeros(X.shape[1] * E),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 85, "gtol": 2.0e-6, "ftol": 1.0e-10},
    )
    assert np.isfinite(result.fun) and (
        result.success or np.max(abs(result.jac)) < 2.0e-5
    ), result.message
    W = result.x.reshape(X.shape[1], E)
    return W - W.mean(1, keepdims=True)


def paired(X, rows, labels, off, task, shuffle):
    i, j, a, b, y, w = make_pairs(rows, labels, off, task, shuffle)
    active, rev = np.unique(np.r_[i, j], return_inverse=True)
    i, j = np.split(rev, 2)

    def objective(z):
        m = z[i, a] - z[j, a] - z[i, b] + z[j, b]
        loss = w @ (np.logaddexp(m, 0) - y * m)
        h = w * (expit(m) - y)
        grad = np.zeros_like(z)
        for r, c, sg in [(i, a, 1), (j, a, -1), (i, b, -1), (j, b, 1)]:
            np.add.at(grad, (r, c), sg * h)
        return loss, grad

    return solve(X[active], objective, 0.0025)


def unpaired(X, rows, labels, off, task):
    # Independent enzyme-specific listwise regressions, same features, no paired objective.
    y = np.zeros((len(X), E))
    groups = []
    cols = []
    instances = []
    weights = []
    for t, rs in enumerate(labels):
        for r in rs:
            n = off[t + 1] - off[t]
            weights.append(1.0 / (len(rows) * len(rs)))
            y[off[t] + np.array(sorted(r[task])), r[0]] = weights[-1] / len(r[task])
            groups.extend([len(weights) - 1] * n)
            cols.extend([r[0]] * n)
            instances.extend(range(off[t], off[t + 1]))
    rows_idx = np.asarray(instances)
    cols = np.asarray(cols)
    groups = np.asarray(groups)
    w = np.asarray(weights)
    target = y[rows_idx, cols]
    starts = np.r_[0, np.where(np.diff(groups))[0] + 1]

    def objective(z):
        v = z[rows_idx, cols]
        vm = np.maximum.reduceat(v, starts)
        a = np.exp(v - vm[groups])
        den = np.add.reduceat(a, starts)
        val = w @ (np.log(den) + vm) - target @ v
        grad = np.zeros_like(z)
        grad[rows_idx, cols] = a * w[groups] / den[groups] - target
        return val, grad

    return solve(X, objective, 0.001)


def fit(rows, data, src, controls=True):
    sc = standardizer(rows, data)
    xs = [transformed(data[t["s"]], sc) for t in rows]
    off = np.r_[0, np.cumsum(list(map(len, xs)))]
    x = np.vstack(xs)
    labels = [training_labels(t, src, data[t["s"]]) for t in rows]
    results = dict(scale=sc[0], clip=sc[1])
    for k, task in enumerate(TASKS, 1):
        results[task] = paired(x, rows, labels, off, k, False)
        results["reg_" + task] = unpaired(x, rows, labels, off, k)
        if controls:
            results["perm_" + task] = paired(x, rows, labels, off, k, True)
    return results


def shifts(g, model):
    x = transformed(g, (model["scale"], model["clip"]))

    def shift(matrix):
        a = 1.5 * np.tanh((x @ matrix) / 1.5)
        return (a - a.mean(1, keepdims=True))[g["idx"]].T

    out = {}
    for arm, prefix in [("Matched", ""), ("Unpaired", "reg_"), ("Shuffled", "perm_")]:
        if prefix + "primary" not in model:
            continue
        out[arm] = shift(0.75 * model[prefix + "primary"] + 0.25 * model[prefix + "all"])
    out["Primary"] = shift(model["primary"])
    out["Union"] = shift(model["all"])
    out["Pooled"] = np.zeros_like(out["Matched"])
    out["UnpairedCal"] = out["Unpaired"]
    return out


def tilted(p, h, strength):
    if strength == 0 or not np.any(h):
        return p.copy()
    return mass(p * np.exp(strength * h))


def pooled(name, rows, graphs, seed):
    c = json.loads((R / f"{name}_choice.json").read_text())
    assert c["protocol"] == name
    values = scores(name, seed, rows)
    return {t["eid"]: blend(graphs[t["s"]], values[t["eid"]], c) for t in rows}
