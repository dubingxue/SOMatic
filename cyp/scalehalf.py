"""Cross-enzyme transfer with bounded residue interactions and pocket interpolation."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax as simplex
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from isopanel import ENZ, E, IX, label_arrays, pairs, digest, pave
from protein import ACCESSIONS

THREE = IX["3A4"]


def load_features():
    with np.load("cache/protein.npz", allow_pickle=False) as z:
        if list(z["accessions"]) != ACCESSIONS:
            raise ValueError("Protein rows do not match the nine-CYP order")
        p, b, mask = z["pockets"].astype(float), z["tokens"], z["valid"]
    if p.shape != (9, 320) or b.shape != (9, 22, 236) or mask.shape != (9, 22):
        raise ValueError("Unexpected shape for pocket or aligned residue features")
    if not (np.isfinite(p).all() and np.isfinite(b).all() and mask.any(1).all()):
        raise ValueError("Invalid protein descriptors")
    return p, b, mask


def embed(raw, mu, sd):
    x = np.clip((raw - mu) / sd, -5, 5)
    assert x.shape[1] == 1240
    x = x - x.mean(0)
    for a, b in [(0, 152), (152, 920), (920, 1240)]:
        x[:, a:b] /= np.sqrt(b - a)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def incidence(v, w):
    return np.bincount(v[:, 2:].ravel(), weights=w.repeat(2) / 2, minlength=E)


def balance(v, w, keep):
    # Two damped passes, bounded per pass to avoid domination by single substrates.
    for _ in range(2):
        m = incidence(v, w)
        mult = np.clip(1 / (len(keep) * np.maximum(m, 1e-10)), 0.25, 4)
        w = w * np.sqrt(mult[v[:, 2]] * mult[v[:, 3]])
        w = w / w.sum()
    return w


def fit(x, v, w, phi, reg=0.005):
    active, rev = np.unique(v[:, :2].ravel(), return_inverse=True)
    xa = np.ascontiguousarray(x[active])
    i, j = rev.reshape(-1, 2).T
    e, f = v[:, 2:].T
    a, b, c, d = i * E + e, j * E + f, i * E + f, j * E + e
    dest = np.concatenate([a, b, c, d])

    def fun(flat):
        coef = flat.reshape(xa.shape[1], -1)
        z = (xa @ coef @ phi.T).ravel()
        margin = z[a] + z[b] - z[c] - z[d]
        loss = w @ np.logaddexp(0, -margin) + reg * 0.5 * (flat @ flat)
        dz = -w * expit(-margin)
        grad = np.bincount(
            dest, weights=np.concatenate([dz, dz, -dz, -dz]), minlength=len(z)
        ).reshape(-1, E)
        return loss, (xa.T @ (grad @ phi)).ravel() + reg * flat

    sol = minimize(
        fun,
        np.zeros(x.shape[1] * phi.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=90, gtol=1e-6, ftol=1e-11),
    )
    assert sol.success, sol.message
    return sol.x.reshape(x.shape[1], -1), sol.nit


def masked(tr, src, skip):
    filtered = []
    sub = {}
    for t in tr:
        rec = [r for r in t["records"] if IX[r["en"]] not in skip]
        if rec:
            filtered.append(dict(t, records=rec))
            sub[t["s"]] = {r["en"]: src[t["s"]][r["en"]] for r in rec}
    return filtered, sub


def stable_anchor(log_scores):
    # Eliminate sub-picounit log differences caused by vector vs scalar execution.
    # Apply the same rule to the reference and all arms before ranking.
    return np.round(log_scores, decimals=11)


def geometry(k, b, shuffled=False):
    keep = np.array(k)
    n, r, d = b.shape
    # Center per aligned position, omit alignment gaps from attention.
    if shuffled:
        valid = load_features()[2]
        b = b.copy()
        for enid in sorted(set(range(n)) - set(keep)):
            ix = np.flatnonzero(valid[enid])
            b[enid, ix] = b[enid, np.random.default_rng(20261216).permutation(ix)]
    center = b[keep].mean(axis=0)
    b = b - center
    b /= np.sqrt((b[keep] ** 2).sum(-1).mean(0)[:, None] + 0.15)
    # Sum of a shared residue kernel and a position-specific kernel.
    def kernel(x, y):
        u = x.reshape(-1, d) @ y.reshape(-1, d).T
        return u * (0.40 + 0.60 * np.tile(np.eye(r), (len(x), len(y))))

    kk = kernel(b[keep], b[keep])
    eig, q = np.linalg.eigh(kk)
    take = eig > 1e-8
    use = np.where(take)[0][-32:]
    basis_ = kernel(b, b[keep]) @ (q[:, use] / np.sqrt(eig[use]))
    keys = basis_.reshape(n, r, -1)
    keys /= np.sqrt((keys[keep] ** 2).sum(-1).mean())
    flat = b.reshape(n, -1)
    dist = ((flat[:, None] - flat[keep]) ** 2).sum(-1)
    scale = np.median(dist[keep][np.triu_indices(len(keep), 1)])
    weights = simplex(-2 * dist / scale, axis=1)
    return keys, weights


def design(tr, D, src, skip):
    tr, sub = masked(tr, src, skip)
    ys, seen, ls, ranges = label_arrays(tr, D, sub)
    keep = np.asarray(sorted(set(sum(seen, []))))
    assert set(keep) == set(range(E)) - skip
    v, w, _, counts = pairs(ys, seen, ranges)
    assert not (set(v[:, 2:].ravel()) & skip)
    w = w.numpy().astype(float)
    wb = balance(v, w, keep)
    raw = [D[digest(t["s"])]["x"] for t in tr]
    arr = np.vstack(raw)
    # Equal substrate weights, computed without materializing an extra centered matrix.
    scale = StandardScaler().fit(
        arr, sample_weight=np.concatenate([np.full(len(x), 1 / len(x)) for x in raw])
    )
    mu, sd = scale.mean_, scale.scale_
    active, rev = np.unique(v[:, :2].ravel(), return_inverse=True)
    X = np.vstack([embed(a, mu, sd) for a in raw])[active]
    vv = v.copy()
    vv[:, :2] = rev.reshape(-1, 2)
    target = np.concatenate([(0.6 * y[0] + 0.4 * y[1]).sum(1) / len(es) for y, es in zip(ys, seen)])
    return dict(
        keep=keep,
        x=X,
        v=vv,
        w=wb,
        mu=mu,
        sd=sd,
        raw=arr,
        target=target,
        meta=dict(
            train=len(tr),
            records=sum(map(len, seen)),
            terms=len(v),
            paired=counts[1],
            training_enzymes="|".join(ENZ[e] for e in keep),
            weight3=incidence(v, wb)[THREE],
            excluded_labels=sum(len(set(row) & skip) for row in seen),
        ),
    )


def weights(pack):
    v = pack["v"]
    keep = pack["keep"]
    core = ~np.any(v[:, 2:] == THREE, axis=1)
    w = pack["w"] * np.where(core, 1.0, 0.5)
    w /= w.sum()
    _, idx = np.unique(np.sort(v[core, 2:], axis=1), axis=0, return_inverse=True)
    mass = np.bincount(idx, weights=w[core])
    new = 0.5 * mass + 0.5 * np.sqrt(mass) * mass.sum() / np.sqrt(mass).sum()
    out = w.copy()
    out[core] *= (new / mass)[idx]
    assert np.all(out > 0) and abs(out.sum() - 1) < 1e-10
    assert np.all(out[~core] == w[~core])
    eff = lambda m: m.sum() ** 2 / (m @ m)
    assert eff(new) >= eff(mass) - 1e-10
    return (
        w,
        out,
        dict(
            edges=len(mass), prior_eff=eff(mass), balanced_eff=eff(new), w3=incidence(v, out)[THREE]
        ),
    )


def pocket_basis(k, p):
    h = p - p[k].mean(0)
    gram = h @ h.T / np.mean(np.sum(h[k] ** 2, axis=1))
    eig, vec = np.linalg.eigh(gram[k][:, k])
    keep = eig > 1e-10
    phi = gram[:, k] @ (vec[:, keep] / np.sqrt(eig[keep]))
    d = gram.diagonal()[:, None] + gram.diagonal() - 2 * gram
    scale = np.median(d[k][:, k][np.triu_indices(len(k), 1)])
    if scale <= 0:
        raise ValueError("Degenerate pocket distances")
    return phi, simplex(-2 * d[:, k] / scale, axis=1)


def train(pack, proteins, rebalance=False):
    """Fit both coefficients in the observed CYP subspace."""
    p, b, mask = proteins
    x, v, k = [pack[t] for t in ("x", "v", "keep")]
    w = weights(pack)[int(rebalance)]
    keys, _ = geometry(tuple(k), b)
    avg = (keys * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
    _, d, vt = np.linalg.svd(avg[k], full_matrices=False)
    basis = vt[d > 1.0e-9].T
    coef, _ = fit(x, v, w, avg @ basis, reg=0.002)
    phi, transfer = pocket_basis(k, p)
    pocket, _ = fit(x, v, w, phi, reg=0.005)
    return keys, mask, coef @ basis.T, phi @ pocket.T, transfer


def predict(pack, model, g, held):
    """Return class scores plus the two additive contributions to each logit."""
    keys, mask, coef, wp, transfer = model
    x = embed(g["x"], pack["mu"], pack["sd"])
    k = pack["keep"]
    if set(k).intersection(held):
        raise ValueError("Held CYP in training")
    y = wp @ x.T
    y[list(held)] = transfer[list(held)] @ y[k]
    y -= y[k].mean(0)
    z = (x @ coef @ keys.reshape(-1, keys.shape[-1]).T).reshape(len(x), E, -1)
    terms = np.tanh(z) * mask[None, :, :] / mask.sum(1)[None, :, None]
    terms = terms - terms[:, k].mean(1, keepdims=True)
    b = terms.sum(2).T
    a = y * np.sqrt(np.mean(b[k] ** 2)) / max(np.sqrt(np.mean(y[k] ** 2)), 1e-12)
    return 0.5 * (b + a), 0.5 * terms, 0.5 * a


def anchor(pack):
    return ExtraTreesRegressor(n_estimators=40, max_features=24, min_samples_leaf=2,
                               random_state=38123, n_jobs=1).fit(pack["raw"], pack["target"])


def protect(forest, g, scores):
    idx = g["idx"]
    mu = stable_anchor(np.log(0.001 + forest.predict(g["x"])) - np.log(g["size"]))
    aux = pave(mu[idx], (mu + 0.5 * scores)[:, idx])
    return aux[:, np.unique(idx, return_index=True)[1]]
