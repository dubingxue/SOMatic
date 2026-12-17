"""Extend the existing first outer partition to all five public folds."""
from split import *
from pathlib import Path
from local_rank import R, Z

PUBLIC = ["public_scaffold", "public1", "public2", "public3", "public4"]


def make():
    R.mkdir(parents=True, exist_ok=True)
    Z.mkdir(parents=True, exist_ok=True)
    d = json.loads((F / "public.json").read_text())
    ss = sorted(d)
    ms = [Chem.MolFromSmiles(s) for s in ss]
    groups = list(map(sk, ms))
    conn = list(map(key, ms))
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    vectors = [fp.GetFingerprint(m) for m in ms]
    all_groups = set()
    all_s = set()
    audit = []
    for name, (_, indices) in zip(PUBLIC, GroupKFold(5).split(ss, groups=groups)):
        test = set(indices)
        tg = {groups[i] for i in test}
        tc = {conn[i] for i in test}
        assert not tg & all_groups and not test & all_s
        all_groups.update(tg)
        all_s.update(test)
        sim = np.array(
            [DataStructs.BulkTanimotoSimilarity(vectors[i], vectors) for i in sorted(test)]
        ).max(0)
        tr, te = [], []
        for i, s in enumerate(ss):
            e = digest(s)
            t = dict(s=s, eid=e, g=groups[i])
            if i in test:
                te.append(
                    dict(
                        **t,
                        panel=name,
                        records=[
                            dict(en=en, rid=e + en, sites=v["sites"]) for en, v in d[s].items()
                        ]
                    )
                )
                status = "test"
            elif conn[i] in tc or groups[i] in tg or sim[i] >= 0.90:
                status = "excluded"
            else:
                tr.append(
                    dict(
                        **t,
                        records=[
                            dict(en=en, rid=en + "_" + str(v["row"]), sites=v["sites"])
                            for en, v in sorted(d[s].items())
                        ]
                    )
                )
                status = "training"
            audit.append(
                dict(
                    panel=name, eid=e, group=digest(groups[i]), status=status, max_similarity=sim[i]
                )
            )
        te.sort(key=lambda t: t["eid"])
        for k, (_, ids) in enumerate(GroupKFold(3).split(tr, groups=[t["g"] for t in tr])):
            for i in ids:
                tr[i]["fold"] = k
        assert not {t["g"] for t in tr} & tg
        path = F / (name + ".json")
        if name == PUBLIC[0]:
            assert json.loads(path.read_text()) == [tr, te]
        else:
            path.write_text(json.dumps([tr, te]))
        print(name, len(tr), len(te), len(tg), sum(len(t["records"]) for t in te))
    assert len(all_s) == len(ss) and sum(map(len, d.values())) == 2003
    print(len(all_s), len(all_groups))
    write(R / "public_folds.csv", audit)


if __name__ == "__main__":
    make()
