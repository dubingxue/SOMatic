"""Form predictions without test annotations and verify coverage before scoring."""
import sys, time
import numpy as np
from guard_model import enrich, MODEL, WORK
from guard_scores import rank_scores, NAMES, SAFE
from joint_scores import spec, load, W, seeds, PUBLIC, old_models, pooled


def cache(name):
    start = time.time()
    tr, te = spec(name)
    assert not {r["eid"] for r in tr} & {r["eid"] for r in te}
    gs = {t["s"]: enrich(t["s"]) for t in te}
    priors = [pooled(name, te, gs, k) for k in seeds]
    nets = {a: [load(W / f"{name}_{a}_{k}.npz") for k in seeds] for a in ["joint", "ordinary"]}
    model = load(MODEL / (name + ".npz"))
    model.update(load(MODEL / (name + "_graph.npz")))
    old = old_models(name)
    preds = {}
    ids = [NAMES.index(a) for a in SAFE]
    for t in te:
        e = t["eid"]
        g = gs[t["s"]]
        blocks = [np.stack([s[e] for s in priors])] + [
            np.stack([s[e] for s in nets[arm]]) for arm in ["joint", "ordinary"]
        ]
        arr = []
        for k in range(4):
            out, _ = rank_scores(g, old, model, *[v[k] if k < 3 else v.mean(0) for v in blocks])
            top = out == out.max(-1, keepdims=True)
            assert (top[ids] == top[0]).all()
            arr.append(out)
        preds[e] = np.stack(arr)
    np.savez_compressed(WORK / f"{name}.npz", _arms=np.array(NAMES), **preds)
    print(name, len(preds), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or PUBLIC:
        cache(name)
