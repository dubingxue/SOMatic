"""Reconstruct the first public scaffold fold for cross-checking."""
from prepare import *
import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import GroupKFold


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def split_data(public_only=True):
    d = json.loads((F / "public.json").read_text())
    smiles = sorted(d)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    graph = {}
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        graph[s] = (key(m), sk(m), fp.GetFingerprint(m))
    public = [graph[s] for s in smiles]
    out = []
    audit = []
    names = ["public_scaffold"]
    for name in names:
        is_scaf = name != "substrate"
        folds = list(GroupKFold(n_splits=5).split(smiles, groups=[x[1] for x in public]))
        seen = internal = {smiles[j] for j in folds[0][1]}
        test = [
            dict(
                panel=name,
                s=s,
                eid=digest(s),
                rid=digest(s) + en,
                en=en,
                sites=v["sites"],
                g=graph[s][1],
            )
            for s in sorted(seen)
            for en, v in d[s].items()
        ]
        conn = {graph[s][0] for s in seen}
        outer_scaf = {graph[s][1] for s in internal}
        similarities = np.array(
            [
                DataStructs.BulkTanimotoSimilarity(graph[s][2], [t[2] for t in public])
                for s in sorted(seen)
            ]
        )
        tr = []
        reasons = Counter()
        for i, s in enumerate(smiles):
            co, sc, _ = public[i]
            reason = "included"
            if co in conn:
                reason = "same_connectivity"
            elif is_scaf and sc in outer_scaf:
                reason = "same_scaffold"
            elif similarities[:, i].max() >= 0.90:
                reason = "high_similarity"
            reasons[reason] += 1
            audit.append(
                dict(
                    protocol=name,
                    molecule=digest(s),
                    status=reason,
                    max_similarity=similarities[:, i].max(),
                )
            )
            if reason != "included":
                continue
            tr.append(
                dict(
                    s=s,
                    eid=digest(s),
                    g=sc if is_scaf else co,
                    records=[
                        dict(en=en, sites=v["sites"], rid=en + "_" + str(v["row"]))
                        for en, v in sorted(d[s].items())
                    ],
                )
            )
        assert not (conn & {graph[x["s"]][0] for x in tr})
        assert not is_scaf or not outer_scaf & {x["g"] for x in tr}
        inner = list(GroupKFold(3).split(tr, groups=[t["g"] for t in tr]))
        for j, (a, b) in enumerate(inner):
            assert not {tr[i]["g"] for i in a} & {tr[i]["g"] for i in b}
            for i in b:
                tr[i]["fold"] = j
        assert all("fold" in t for t in tr)
        side = defaultdict(list)
        for r in test:
            side[r["panel"], r["eid"]].append(r)
        te = []
        for (p, e), rr in sorted(side.items()):
            assert len(set((r["s"], r["g"]) for r in rr)) == 1
            s = rr[0]["s"]
            te.append(
                dict(
                    s=s,
                    eid=e,
                    g=rr[0]["g"],
                    panel=p,
                    records=[dict(en=r["en"], rid=r["rid"], sites=r["sites"]) for r in rr],
                )
            )
        print(
            name,
            len(tr),
            sum(len(t["records"]) for t in tr),
            Counter(t["panel"] for t in te),
            reasons,
            flush=True,
        )
        (F / (name + ".json")).write_text(json.dumps([tr, te]))
        for t in tr + te:
            out.append(
                dict(
                    protocol=name,
                    panel=t.get("panel", "train"),
                    id=t["eid"],
                    group_hash=digest(t["g"]),
                    fold=t.get("fold", ""),
                    records=len(t["records"]),
                )
            )
    prefix = "results/public_"
    write(prefix + "partitions.csv", out)
    write(prefix + "exclusions.csv", audit)


if __name__ == "__main__":
    split_data()
