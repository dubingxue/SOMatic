"""Conditional site assignment given enzyme-wise counts and site-wise occupancy."""
from cyp_model import *
from scipy.sparse import csr_matrix
import sys


def exact_design(labels, off, task, shuffle=False, seed=20261215):
    rng = np.random.default_rng(seed)
    rr = []
    cc = []
    vv = []
    weights = []
    sizes = []
    correct = []
    n = 0
    for mol, rs in enumerate(labels):
        ids = [r[0] for r in rs]
        if len(ids) < 2:
            continue
        if shuffle:
            rng.shuffle(ids)
        start = len(sizes)
        for a, b in combinations(range(len(rs)), 2):
            u, v = rs[a][task], rs[b][task]
            if not (u - v and v - u):
                continue
            active = sorted(u ^ v)
            slots = len(u - v)
            choices = list(combinations(active, slots))
            assert len(choices) >= 2
            sizes.append(len(choices))
            correct.append(n + choices.index(tuple(sorted(u - v))))
            for subset in choices:
                for i in subset:
                    p = (off[mol] + i) * E
                    rr.extend([n, n])
                    cc.extend([p + ids[a], p + ids[b]])
                    vv.extend([1.0, -1.0])
                n += 1
        m = len(sizes) - start
        if m:
            weights.extend([1.0 / m] * m)
    assert n > 0
    A = csr_matrix((vv, (rr, cc)), shape=(n, off[-1] * E))
    w = np.array(weights)
    w /= w.sum()
    return A, w, np.array(sizes), np.array(correct)


def conditional_loss(A, w, sizes, correct):
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    q = np.repeat(np.arange(len(sizes)), sizes)
    at = A.T.tocsr()

    def loss(z):
        v = A @ z.ravel()
        top = np.maximum.reduceat(v, starts)
        exp = np.exp(v - top[q])
        den = np.add.reduceat(exp, starts)
        obj = w @ (np.log(den) + top - v[correct])
        grad = exp * (w / den)[q]
        grad[correct] -= w
        return obj, (at @ grad).reshape(z.shape)

    return loss


def fit_exact(rows, data, src):
    scale = standardizer(rows, data)
    xs = [transformed(data[t["s"]], scale) for t in rows]
    off = np.r_[0, np.cumsum(list(map(len, xs)))]
    x = np.vstack(xs)
    labels = [training_labels(t, src, data[t["s"]]) for t in rows]
    result = {}
    for task, ep in enumerate(TASKS, 1):
        for shuffle in [False, True]:
            A, w, n, observed = exact_design(labels, off, task, shuffle)
            ids = np.unique(A.indices // E)
            B = A[:, (ids[:, None] * E + np.arange(E)).ravel()]
            f = conditional_loss(B, w, n, observed)
            assert np.isclose(f(np.zeros((len(ids), E)))[0], w @ np.log(n))
            result[("shuffle_" if shuffle else "exact_") + ep] = solve(x[ids], f, 0.0025)
            result["n_" + ep] = len(w)
    return result


def exact_shifts(g, m, ex):
    x = transformed(g, (m["scale"], m["clip"]))
    out = {}
    for key, k in [("Conditional", "exact_"), ("Null", "shuffle_")]:
        w = 0.75 * ex[k + "primary"] + 0.25 * ex[k + "all"]
        a = 1.5 * np.tanh(x @ w / 1.5)
        out[key] = (a - a.mean(1, keepdims=True))[g["idx"]].T
    h = shifts(g, m)
    out["HalfMix"] = 0.5 * (out["Conditional"] + h["Unpaired"])
    for a in ["Matched", "Unpaired", "Pooled"]:
        out[a] = h[a]
    return out


def reorder(prior, proposed):
    # Reassign the two existing rank scores only when their order must flip.
    # A cutoff tie is left intact, including the tie with position three.
    p = prior.copy()
    rank = np.argsort(-prior, kind="stable")
    i, j = rank[:2]
    if len(rank) > 2 and prior[j] == prior[rank[2]]:
        return p
    if proposed[i] < proposed[j]:
        p[i], p[j] = prior[j], prior[i]
    return p


if __name__ == "__main__":
    src = json.loads((F / "public.json").read_text())
    data = {s: representation(s) for s in sorted(src)}
    for name in sys.argv[1:] or PUBLIC + ["deployment"]:
        rows = json.loads((F / (name + ".json")).read_text())[0]
        model = fit_exact(rows, data, {t["s"]: src[t["s"]] for t in rows})
        np.savez_compressed(MODELS / f"{name}_exact.npz", **model)
        print(name, model["n_primary"], model["n_all"], flush=True)
