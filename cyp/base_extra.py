"""Fit the original ExtraTrees ranker without retaining extra fold estimators."""
import sys, json
import numpy as np
from baseline import inputs, fit, predict, seeds, F
from outer_folds import PUBLIC


def run(name):
    assert name in PUBLIC[1:]
    tr, te = json.loads((F / (name + ".json")).read_text())
    assert not {r["g"] for r in tr} & {r["g"] for r in te}
    data = {t["s"]: inputs(t["s"]) for t in tr + te}
    preds = {}
    for k in range(3):
        train = [t for t in tr if t["fold"] != k]
        val = [t for t in tr if t["fold"] == k]
        preds.update(predict(fit(train, data, 13), val, data))
        print(name, k, flush=True)
    np.savez_compressed(F / f"{name}_oof.npz", **preds)
    for seed in seeds:
        np.savez_compressed(F / f"{name}_{seed}.npz", **predict(fit(tr, data, seed), te, data))
        print(name, seed, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or PUBLIC[1:]:
        run(n)
