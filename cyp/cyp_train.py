"""Inner calibration then final training. No outer labels in training or model selection."""
from cyp_model import *
import time, sys


def train(name, src, data):
    start = time.time()
    rows = json.loads((F / (name + ".json")).read_text())[0]
    train_src = {r["s"]: src[r["s"]] for r in rows}
    assert len(rows) == len(train_src)
    base = pooled(name, rows, data, "oof")
    grids = {arm: [] for arm in ["Matched", "Unpaired"]}
    for fold in range(3):
        tr = [t for t in rows if t["fold"] != fold]
        va = [t for t in rows if t["fold"] == fold]
        assert not {t["g"] for t in tr} & {t["g"] for t in va}
        est = fit(tr, data, {r["s"]: train_src[r["s"]] for r in tr}, False)
        for t in va:
            g = data[t["s"]]
            h = shifts(g, est)
            p = base[t["eid"]]
            target = np.zeros((E, len(p)))
            for r in t["records"]:
                y = train_src[t["s"]][r["en"]]
                for sites in [y["sites"], y["levels"][0]]:
                    target[IX[r["en"]], sites] += 0.5 / (len(sites) * len(t["records"]))
            assert np.isclose(target.sum(), 1.0)
            for arm, vals in grids.items():
                q = p[None, None, :] * np.exp(
                    np.asarray(STRENGTHS)[:, None, None] * h[arm][None, :, :]
                )
                lp = np.log((q / q.sum(2, keepdims=True)).clip(min=1e-12))
                vals.append(-(target[None, :, :] * lp).sum((1, 2)))
        print(name, fold, round(time.time() - start, 1), flush=True)
    chosen = {}
    audit = []
    for arm, grid in grids.items():
        assert len(grid) == len(rows)
        loss = np.mean(grid, axis=0)
        chosen[arm] = STRENGTHS[np.argmin(loss)]
        for strength, value in zip(STRENGTHS, loss):
            audit.append(
                dict(
                    name=name,
                    arm=arm,
                    strength=strength,
                    n=len(rows),
                    loss=value,
                    selected=int(strength == chosen[arm]),
                )
            )
    write(REPORT / f"{name}_calibration.csv", audit)
    model = fit(rows, data, train_src, True)
    model.update(strength=chosen["Matched"], unpaired_strength=chosen["Unpaired"])
    np.savez_compressed(MODELS / f"{name}.npz", **model)
    print(name, "fitted", chosen, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or PUBLIC + ["deployment"]
    src = json.loads((F / "public.json").read_text())
    data = {s: representation(s) for s in sorted(src)}
    print("Feature cache ready", len(data), flush=True)
    for name in names:
        train(name, src, data)
