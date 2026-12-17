"""Joint CYP by site allocation. All margins used at inference are predictions or training constants."""
from cyp_model import (
    ENZ,
    IX,
    E,
    F,
    R,
    PUBLIC,
    seeds,
    digest,
    representation,
    standardizer,
    transformed,
    training_labels,
    solve,
    unpaired,
    mass,
    write,
    pooled,
    MODELS,
    keyname,
)
from cyp_exact import exact_shifts
from local_rank import features
from neural_rank import nx
from pathlib import Path
import json, time, sys
import numpy as np

J = Path("coupling")
M = J / "models"
T = J / "reports"
W = J / "work"
for directory in (M, T, W, J / "export"):
    directory.mkdir(parents=True, exist_ok=True)


def spec(name):
    return json.loads((F / (name + ".json")).read_text())


def targets(t, src, g, shuffle=None):
    labels = training_labels(t, src, g)
    en = np.array([r[0] for r in labels])
    if shuffle is not None:
        shuffle.shuffle(en)
    Y = np.zeros((E, len(g["size"])))
    for k, (_, primary, all_) in zip(en, labels):
        for idx, frac in [(primary, 0.6), (all_, 0.4)]:
            Y[k, list(idx)] += frac / len(idx)
    assert np.allclose(Y.sum(1)[en], 1.0)
    return Y, en


def allocation(logits, rows, cols, tol=2e-10, max_iter=500):
    """Batched, positive kernel with exact support and zero-margin masks. Return joint mass."""
    z = np.asarray(logits, float)
    r = np.asarray(rows, float)
    c = np.asarray(cols, float)
    assert z.shape[-2:] == (r.shape[-1], c.shape[-1])
    assert np.allclose(r.sum(-1), 1) and np.allclose(c.sum(-1), 1)
    assert np.all(r >= 0) and np.all(c >= 0)
    kernel = np.exp(z - z.max(axis=-1, keepdims=True))
    v = c
    tiny = 1.0e-100
    for it in range(max_iter):
        u = r / np.maximum(np.matmul(kernel, v[..., None])[..., 0], tiny)
        v = c / np.maximum(np.matmul(u[..., None, :], kernel)[..., 0, :], tiny)
        if it % 4 == 3:
            q = kernel * u[..., None] * v[..., None, :]
            err = np.max(np.abs(q.sum(-1) - r))
            if err < tol:
                return q
    raise ArithmeticError(f"marginal error {err}")


def project(logits, freq, prior):
    return allocation(logits, freq, prior) / freq[..., None]


def batches(rows, src, data, shuffle=False):
    rng = np.random.default_rng(20261215) if shuffle else None
    yr = []
    active = []
    w = []
    for i, t in enumerate(rows):
        g = data[t["s"]]
        y, en = targets(t, src, g, rng)
        if len(en) < 2:
            continue
        use = np.flatnonzero(y.sum(0) > 0)
        if len(use) < 2:
            continue
        active.append((i, use))
        yr.append(y[:, use] / len(en))
    n = max(y.shape[1] for y in yr)
    Y = np.zeros((len(yr), E, n))
    for i, y in enumerate(yr):
        Y[i, :, : y.shape[1]] = y
    return Y, active


def transport_objective(y, ix, valid):
    r = y.sum(2)
    c = y.sum(1)
    count = len(y)

    def loss(z):
        block = z[ix].transpose(0, 2, 1)
        p = allocation(block, r, c, tol=1e-9)
        grad = (p - y) / count
        # The Fenchel-Young gradient is plan minus observation.
        value = np.sum(grad * block) - np.sum(p * np.log(np.maximum(p, 1e-100))) / count
        out = np.zeros_like(z)
        out[ix[valid]] = grad.transpose(0, 2, 1)[valid]
        return value, out

    return loss


def fit_transport(rows, src, data, scale, shuffle=False):
    y, active = batches(rows, src, data, shuffle)
    xs = []
    ix = np.zeros((len(active), y.shape[2]), int)
    ok = np.zeros_like(ix, bool)
    n = 0
    for j, (i, ids) in enumerate(active):
        g = data[rows[i]["s"]]
        xs.append(transformed(g, scale)[ids])
        ix[j, : len(ids)] = np.arange(n, n + len(ids))
        ok[j, : len(ids)] = True
        n += len(ids)
    x = np.vstack(xs)
    return solve(x, transport_objective(y, ix, ok), 0.0025)


def fit_linear(name, data, src):
    tr, _ = spec(name)
    src = {t["s"]: src[t["s"]] for t in tr}
    scale = standardizer(tr, data)
    a = fit_transport(tr, src, data, scale)
    null = fit_transport(tr, src, data, scale, True)
    labels = [training_labels(t, src, data[t["s"]]) for t in tr]
    hist = np.bincount([q[0] for rs in labels for q in rs], minlength=E).astype(float)
    prior = hist / hist.sum()
    old = load(MODELS / f"{name}.npz")
    assert np.allclose(old["scale"], scale[0])
    # Same label mixture as the allocation fit, with separate conventional heads.
    b = 0.6 * old["reg_primary"] + 0.4 * old["reg_all"]
    np.savez_compressed(
        M / f"{name}.npz",
        scale=scale[0],
        clip=scale[1],
        linear=a,
        null=null,
        standard=b,
        freq=prior,
    )
    print(name, len(tr), np.round([np.linalg.norm(v) for v in [a, null, b]], 3), flush=True)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def signals(g, model):
    x = transformed(g, (model["scale"], model["clip"]))

    def bounded(W):
        r = 1.5 * np.tanh(x @ W / 1.5)
        return 0.5 * (r - r.mean(1, keepdims=True))[g["idx"]].T

    return [bounded(model[v]) for v in ("linear", "standard", "null")]


if __name__ == "__main__":
    src = json.loads((F / "public.json").read_text())
    data = {s: representation(s) for s in sorted(src)}
    for name in sys.argv[1:] or PUBLIC + ["deployment"]:
        fit_linear(name, data, src)
