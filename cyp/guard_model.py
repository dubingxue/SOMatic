"""Conditional site completion with an immutable first prediction."""
from pathlib import Path
import json, sys, time
import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
from joint_cyp import (
    E,
    F,
    IX,
    PUBLIC,
    spec,
    representation,
    standardizer,
    transformed,
    allocation,
    load,
)
from tune_rank import scores, blend, config

G = Path("guarded")
MODEL = G / "models"
REPORT = G / "reports"
WORK = G / "work"
for path in (MODEL, REPORT, WORK, G / "export"):
    path.mkdir(parents=True, exist_ok=True)
KINDS = ("full", "ordinary", "noanchor", "shuffle")


def enrich(s):
    g = representation(s)
    m = Chem.MolFromSmiles(s)
    g["distance"] = Chem.GetDistanceMatrix(m)
    g["z"] = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
    return g


def context(g, p, i):
    """Bounded relative features, with position i defined solely by prior predictions."""
    D = g["distance"]
    d = D[i]
    z = g["z"]
    idx = g["idx"]
    q = np.bincount(idx, weights=p)
    sim = g["x"].astype(float)[:, -768:]
    sim = sim / np.maximum(1e-10, np.linalg.norm(sim, axis=1, keepdims=True))
    sim = (sim @ sim[idx[i]])[idx]
    same = idx == idx[i]
    near = d <= 2
    gap = np.log(np.maximum(p, 1e-12) / max(p[i], 1e-12))
    rel = np.column_stack(
        [
            same,
            z == z[i],
            near,
            d == 1,
            d == 2,
            d == 3,
            d >= 5,
            np.exp(-d / 3),
            d / max(1, d.max()),
            sim,
            sim * near,
            sim * same,
            np.minimum(g["size"][idx] - 1, 3) / 3,
            q[idx],
            p,
            p[i] * same,
            np.clip(gap, -3, 3) / 3,
            np.exp(-D / 2) @ p,
            (z[i] == 6) * near,
            (z == 6) * near,
            (z == 7) * near,
            (z[i] == 7) * near,
        ]
    )
    return (rel - rel.mean(0)) * (1.5 / np.sqrt(rel.shape[1]))


def target(t, g, src, anchor, shuffle=None):
    ids = [IX[r["en"]] for r in t["records"]]
    if shuffle is not None:
        shuffle.shuffle(ids)
    y = np.zeros((len(g["idx"]), E))
    for e, r in zip(ids, t["records"]):
        d = src[t["s"]][r["en"]]
        for sites, w in ((d["levels"][0], 0.6), (d["sites"], 0.4)):
            rest = [j for j in sites if j != anchor]
            if rest:
                y[rest, e] += w / len(rest)
    y /= np.where(y.sum(0) > 0, y.sum(0), 1.0)
    return y / max(1, y.sum())


def pack(rows, src, data, prior, sc, shuffle=False):
    rng = np.random.default_rng(1849) if shuffle else None
    blocks = []
    anchors = []
    for t in rows:
        g = data[t["s"]]
        p = prior[t["eid"]]
        xx = transformed(g, sc)[g["idx"]]
        parts = []
        state = rng.bit_generator.state if rng else None
        for i in np.argsort(-p, kind="stable")[:2]:
            if rng:
                rng.bit_generator.state = state
            y = target(t, g, src, i, rng)
            if not y.any():
                continue
            keep = np.arange(len(p)) != i
            parts.append(
                (xx[keep], context(g, p, i)[keep], np.log(p[keep].clip(min=1.0e-12)), y[keep])
            )
        blocks += parts
        anchors.extend([1.0 / len(parts)] * len(parts))
    x, c, offset, y = zip(*blocks)
    starts = np.r_[0, np.cumsum([len(a) for a in y])[:-1]]
    group = np.repeat(np.arange(len(y)), [len(a) for a in y])
    Y = np.vstack(y)
    assert np.allclose(np.add.reduceat(Y.sum(1), starts), 1)
    w = np.array(anchors)
    w /= w.sum()
    return (
        np.column_stack([np.vstack(x), np.vstack(c)]),
        np.concatenate(offset),
        Y,
        starts,
        group,
        w,
        x[0].shape[1],
    )


def objective(offset, Y, starts, group, w, aux):
    rows = np.add.reduceat(Y, starts, axis=0)
    # Restrict the assignment problem to nonempty rows and columns.
    valid = (rows > 0).sum(1) > 1
    cand = (Y.sum(1) > 0) & valid[group]
    ids = np.flatnonzero(cand)
    grp, ct = np.unique(group[ids], return_counts=True)
    loc = np.arange(len(ids)) - np.repeat(np.cumsum(ct) - ct, ct)
    ix = np.zeros((len(grp), ct.max()), int)
    ok = np.arange(ct.max())[None, :] < ct[:, None]
    ix[ok] = ids
    assert np.all(np.nonzero(ok)[1] == loc)
    yy = (Y[ix] * ok[:, :, None]).transpose(0, 2, 1)
    r = yy.sum(2)
    col = yy.sum(1)
    target = Y * w[group, None]

    def loss(raw):
        delta = raw[:, 1:] - raw[:, 1:].mean(1, keepdims=True)
        v = offset[:, None] + raw[:, :1] + delta
        v = v - np.maximum.reduceat(v, starts, axis=0)[group]
        exp = np.exp(v)
        norm = np.add.reduceat(exp, starts, axis=0)[group]
        value = -(target * (v - np.log(norm))).sum()
        grad = exp / norm * (w[:, None] * rows)[group] - target
        common = grad.sum(1)
        if aux:
            z = delta[ix].transpose(0, 2, 1)
            plan = allocation(z, r, col, tol=1e-9)
            a = w[grp, None, None] * aux
            value += np.sum(a * ((plan - yy) * z - plan * np.log(np.maximum(plan, 1e-100))))
            grad[ids] += (a * (plan - yy)).transpose(0, 2, 1)[ok]
        return value, np.column_stack([common, grad - grad.mean(1, keepdims=True)])

    return loss


def fit(pack, arm):
    x, offset, Y, starts, group, w, base = pack
    if arm == "noanchor":
        x = np.ascontiguousarray(x[:, :base])
    f = objective(offset, Y, starts, group, w, 0.0 if arm == "ordinary" else 0.5)
    reg = np.r_[0.006, np.full(E, 0.0025)]

    def loss(v):
        coef = v.reshape(-1, E + 1)
        val, grad = f(x @ coef)
        return val + 0.5 * np.sum(reg * coef * coef), (x.T @ grad + reg * coef).ravel()

    res = minimize(
        loss,
        np.zeros(x.shape[1] * (E + 1)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 100, "gtol": 2.0e-6, "ftol": 1e-10},
    )
    assert np.isfinite(res.fun) and (res.success or abs(res.jac).max() < 2e-5), res.message
    print(arm, res.nit, round(abs(res.jac).max(), 7), end=" ", flush=True)
    return res.x.reshape(-1, E + 1)


def train(name, src, data):
    tr, te = spec(name)
    assert not {t["eid"] for t in tr} & {t["eid"] for t in te}
    if name in PUBLIC:
        assert not {t["g"] for t in tr} & {t["g"] for t in te}
    data = {t["s"]: data[t["s"]] for t in tr}
    src = {s: src[s] for s in data}
    sc = standardizer(tr, data)
    oof = scores(name, "oof", tr)
    prior = {t["eid"]: blend(data[t["s"]], oof[t["eid"]], config(0.5, 0.25, 0.95)) for t in tr}
    pk = pack(tr, src, data, prior, sc)
    print(name, len(tr), len(pk[3]), flush=True)
    out = {"scale": sc[0], "clip": sc[1]}
    for kind in KINDS:
        start = time.time()
        if kind == "shuffle":
            pk = pack(tr, src, data, prior, sc, True)
        out[kind] = fit(pk, kind)
        print(round(time.time() - start, 1), flush=True)
    np.savez_compressed(MODEL / (name + ".npz"), **out)


def corrections(g, p, i, model, x=None):
    if x is None:
        x = transformed(g, (model["scale"], model["clip"]))[g["idx"]]
    inputs = np.column_stack([x, context(g, p, i)])
    out = {}
    for k in KINDS:
        raw = inputs[:, : len(model[k])] @ model[k]
        d = raw[:, 1:] - raw[:, 1:].mean(1, keepdims=True)
        out[k] = 1.5 * np.tanh((raw[:, :1] + d).T / 1.5)
        if k == "full":
            out["shared"] = 1.5 * np.tanh(raw[:, 0] / 1.5)
            out["delta"] = 1.5 * np.tanh(d.T / 1.5)
    return out


if __name__ == "__main__":
    src = json.loads((F / "public.json").read_text())
    data = {s: enrich(s) for s in sorted(src)}
    for name in sys.argv[1:] or PUBLIC + ["deployment"]:
        train(name, src, data)
