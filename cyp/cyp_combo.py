"""Inner validation for the combined predictor, without opening test outcomes."""
from cyp_model import *
import sys, time

GRID = [(i, j) for i in STRENGTHS for j in STRENGTHS]


def calibrate(name, src, data):
    rows = json.loads((F / (name + ".json")).read_text())[0]
    base = pooled(name, rows, data, "oof")
    prior = []
    for fold in range(3):
        tr = [t for t in rows if t["fold"] != fold]
        va = [t for t in rows if t["fold"] == fold]
        assert not {t["g"] for t in tr} & {t["g"] for t in va}
        est = fit(tr, data, {t["s"]: src[t["s"]] for t in tr}, False)
        for t in va:
            p = base[t["eid"]]
            h = shifts(data[t["s"]], est)
            a, b = np.asarray(GRID).T
            x = a[:, None, None] * h["Matched"] + b[:, None, None] * h["Unpaired"]
            q = p[None, None, :] * np.exp(x)
            lp = np.log((q / q.sum(2, keepdims=True)).clip(min=1.0e-12))
            obj = []
            for r in t["records"]:
                y = src[t["s"]][r["en"]]
                for sites in (y["levels"][0], y["sites"]):
                    obj.append(-lp[:, IX[r["en"]], :][:, sites].mean(1))
            prior.append(np.mean(obj, axis=0))
    losses = np.mean(prior, axis=0)
    best = int(np.argmin(losses))
    table = [
        dict(protocol=name, matched=i, unpaired=j, loss=value, selected=int(n == best))
        for n, ((i, j), value) in enumerate(zip(GRID, losses))
    ]
    write(REPORT / f"{name}_combined.csv", table)
    (MODELS / f"{name}_combined.json").write_text(json.dumps(table[best], indent=2))
    print(name, table[best], flush=True)


if __name__ == "__main__":
    src = json.loads((F / "public.json").read_text())
    data = {s: representation(s) for s in sorted(src)}
    for name in sys.argv[1:] or PUBLIC + ["deployment"]:
        calibrate(name, src, data)
