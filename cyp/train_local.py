"""Grouped cross-fitting for individual component learners."""
import sys, time, json, joblib
from local_rank import *


def run(name, arm, export=False):
    tr, te = json.load(open(F / (name + ".json")))
    started = time.time()
    data = {t["eid"]: features(t["s"]) for t in tr + te}
    print(name, arm, "ready", len(data), round(time.time() - started, 1))
    if arm == "forest":
        fit, predict = train_forest, predict_forest
    elif arm == "net":
        from neural_rank import train_nn, predict_nn

        fit, predict = train_nn, predict_nn
    else:
        raise ValueError(arm)

    def save(k, values):
        for v in values.values():
            assert np.isfinite(v).all()
        np.savez_compressed(Z / f"{name}_{arm}_{k}.npz", **values)
        print(name, arm, k, len(values), round(time.time() - started, 1), flush=True)

    oof = {}
    for k in range(3):
        sub = [r for r in tr if r["fold"] != k]
        v = [r for r in tr if r["fold"] == k]
        assert not set(t["g"] for t in sub) & set(t["g"] for t in v)
        estimator = fit(sub, data, 13)
        oof.update(predict(estimator, v, data))
        print(name, arm, "fold", k, round(time.time() - started, 1), flush=True)
        del estimator
    save("oof", oof)
    # No evaluation labels read. Keep score files separate from selection.
    for seed in seeds:
        estimator = fit(tr, data, seed)
        save(seed, predict(estimator, te, data))
        if export and name in ["public_scaffold"]:
            joblib.dump(estimator, Z / f"{name}_{arm}_{seed}.joblib", compress=1)
        del estimator


if __name__ == "__main__":
    for n in sys.argv[2:]:
        run(n, sys.argv[1], True)
