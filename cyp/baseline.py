"""Nested, entity-balanced refits with a frozen atom encoder."""
import json, sys, time
import joblib
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from split import digest
from encode import sha

F = Path("cache")
seeds = (13, 37, 71)


def inputs(s, folder=F):
    m = Chem.MolFromSmiles(s)
    p = folder / ("one_" + digest(s) + ".npy")
    U = np.load(p)
    assert U.shape == (m.GetNumAtoms(), 768) and np.isfinite(U).all()
    return U, charge(m)


def charge(m):
    rdPartialCharges.ComputeGasteigerCharges(m, nIter=12)
    d = Chem.GetDistanceMatrix(m)
    c = np.array([a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()])
    q = []
    for j, a in enumerate(m.GetAtoms()):
        v = [c[j], a.GetDoubleProp("_GasteigerHCharge")]
        for k in (1, 2):
            nb = c[d[j] == k]
            v.extend([nb.sum(), nb.mean() if len(nb) else np.nan])
        q.append(v)
    return np.array(q)


def transform(sc, q):
    v = sc.transform(q)
    return np.column_stack([np.where(np.isfinite(v), v, 0.0), ~np.isfinite(v)]).astype("float32")


def fit(train, data, seed, ntrees=128):
    ix = []
    ws = []
    ys = []
    for t in train:
        n = len(data[t["s"]][0])
        records = t["records"]
        for r in records:
            target = np.zeros(n, dtype="int8")
            target[r["sites"]] = 1
            ix.append(t["s"])
            ys.append(target)
            ws.append(np.full(n, 1 / (len(train) * len(records) * n)))
    w = np.concatenate(ws)
    y = np.concatenate(ys)
    assert np.allclose(w.sum(), 1)
    q = np.concatenate([data[s][1] for s in ix])
    sc = StandardScaler().fit(q, sample_weight=w)
    x = np.empty((len(y), 780), dtype=np.float32)
    x[:, 768:] = transform(sc, q)
    off = 0
    for s in ix:
        u = data[s][0]
        x[off : off + len(u), :768] = u
        off += len(u)
    assert off == len(y)
    trees = ExtraTreesClassifier(
        n_estimators=ntrees,
        min_samples_leaf=2,
        criterion="gini",
        max_features="sqrt",
        bootstrap=False,
        n_jobs=2,
        random_state=seed,
    )
    trees.fit(x, y, sample_weight=w)
    return sc, trees


def predict(base, rows, data):
    sc, trees = base
    x = [np.column_stack((data[t["s"]][0], transform(sc, data[t["s"]][1]))) for t in rows]
    values = trees.predict_proba(np.concatenate(x))[:, 1]
    return dict(
        zip([t["eid"] for t in rows], np.split(values, np.cumsum([len(a) for a in x])[:-1]))
    )


def run(name):
    start = time.time()
    tr, te = json.loads((F / (name + ".json")).read_text())
    assert not set(t["eid"] for t in tr) & set(t["eid"] for t in te)
    data = {s: inputs(s) for s in sorted(set(t["s"] for t in tr + te))}

    def save(label, a):
        np.savez_compressed(F / f"{name}_{label}.npz", **a)
        print(name, label, len(a), round(time.time() - start, 1), "s", flush=True)

    oof = {}
    for k in range(3):
        train = [t for t in tr if t["fold"] != k]
        valid = [t for t in tr if t["fold"] == k]
        assert not set(t["g"] for t in train) & set(t["g"] for t in valid)
        m = fit(train, data, 13)
        oof.update(predict(m, valid, data))
        print("OOF fold", k, len(valid), round(time.time() - start, 1), flush=True)
        del m
    assert set(oof) == set(t["eid"] for t in tr)
    save("oof", oof)
    for seed in seeds:
        base = fit(tr, data, seed)
        save(seed, predict(base, te, data))
        if name != "substrate":
            joblib.dump(base, F / f"{name}_model_{seed}.joblib", compress=1)
        del base


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
