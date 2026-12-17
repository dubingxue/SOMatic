"""Refit on the complete public set for inference. No evaluation claims from this fit."""
from outer_folds import F, GroupKFold, Chem, digest, sk, R, Z
import json, sys, joblib
import numpy as np
from local_rank import features, train_forest as fit_forest, predict_forest, seeds
from baseline import inputs, fit, predict
from tune_rank import tune

NAME = "deployment"


def make():
    d = json.loads((F / "public.json").read_text())
    tr = [
        dict(
            s=s,
            eid=digest(s),
            g=sk(Chem.MolFromSmiles(s)),
            records=[
                dict(en=en, rid=en + "_" + str(v["row"]), sites=v["sites"])
                for en, v in sorted(d[s].items())
            ],
        )
        for s in sorted(d)
    ]
    assert len(tr) == 679 and sum(len(t["records"]) for t in tr) == 2003
    for k, (_, idx) in enumerate(GroupKFold(3).split(tr, groups=[t["g"] for t in tr])):
        for i in idx:
            tr[i]["fold"] = k
    (F / (NAME + ".json")).write_text(json.dumps([tr, []]))


def run(arm):
    tr = json.loads((F / (NAME + ".json")).read_text())[0]
    if arm == "base":
        data = {r["s"]: inputs(r["s"]) for r in tr}
        fit_a, pred = fit, predict
        p = F / f"{NAME}_oof.npz"
    else:
        data = {r["eid"]: features(r["s"]) for r in tr}
        if arm == "forest":
            fit_a, pred = fit_forest, predict_forest
        elif arm == "net":
            from neural_rank import train_nn, predict_nn

            fit_a, pred = train_nn, predict_nn
        else:
            raise ValueError(arm)
        p = Z / f"{NAME}_{arm}_oof.npz"
    scores = {}
    for k in range(3):
        sub = [r for r in tr if r["fold"] != k]
        valid = [r for r in tr if r["fold"] == k]
        assert not {r["g"] for r in sub} & {r["g"] for r in valid}
        scores.update(pred(fit_a(sub, data, 13), valid, data))
        print(arm, k, flush=True)
    assert len(scores) == len(tr)
    np.savez_compressed(p, **scores)
    for seed in seeds:
        dest = (
            F / f"{NAME}_model_{seed}.joblib"
            if arm == "base"
            else Z / f"{NAME}_{arm}_{seed}.joblib"
        )
        joblib.dump(fit_a(tr, data, seed), dest, compress=1)
        print(arm, seed, flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:] or ["prepare", "base", "forest", "net", "tune"]:
        if a == "prepare":
            make()
        elif a == "tune":
            tune(NAME)
        else:
            run(a)
