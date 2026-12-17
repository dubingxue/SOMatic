"""Audit atom-vector cache for deterministic replay, order and batch effects."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
from rdkit import Chem
from prepare import write, sha
from split import digest

cache = Path("cache")
rows = []
for path in sorted(cache.glob("singleton_*.json")):
    d = json.load(open(path))
    assert d["batch_size"] == 1
    for item in d["features"]:
        f = cache / item["filename"]
        assert sha(f) == item["sha256"] and f.name.startswith("one_")
        m = np.load(f)
        assert (item["atoms"], 768) == m.shape and np.isfinite(m).all()
        rows.append(dict(key=f.name[4:-4], sha256=item["sha256"], atoms=len(m)))
if not rows:
    raise ValueError("Generate the batch size 1 features first")
known = {r["key"]: r for r in rows}
public = json.load(open(cache / "public.json"))
mapped = [known[digest(s)] for s in sorted(public)]
assert len(mapped) == 679
write("results/public_features.csv", mapped)
if len(sys.argv) > 1:
    previous = Path(sys.argv[1])
    for name in ["public_scaffold", "substrate", "scaffold"]:
        tr, te = json.load(open(cache / (name + ".json")))
        groups = {"train": [t["s"] for t in tr]}
        for r in te:
            groups.setdefault(r["panel"], []).append(r["s"])
        for block, smiles in groups.items():
            stats = []
            for s in smiles:
                f = digest(s) + ".npy"
                a = np.load(cache / ("one_" + f))
                b = np.load(previous / f)
                stats.append(
                    [abs(a - b).mean(), abs(a - b).max(), np.corrcoef(a.ravel(), b.ravel())[0, 1]]
                )
            stats = np.array(stats)
            print(
                name,
                block,
                len(smiles),
                np.round(np.median(stats, axis=0), 5),
                sum(stats[:, 2] < 0.99),
            )
print("checked features", len(known), sum(v["atoms"] for v in known.values()))
