"""Select a blend using grouped inner predictions. No outer scoring in this module."""
import sys
import numpy as np
import json
from rdkit import Chem
from local_rank import F, P, Z, R, sym_graph, mass, share
from rank_metrics import MEASURES, measure, pack
from prepare import write
from outer_folds import PUBLIC


def graph(s):
    idx, size = sym_graph(Chem.MolFromSmiles(s))
    return dict(idx=idx, size=size)


def scores(name, seed, rows):
    paths = [
        F / f"{name}_{seed}.npz",
        Z / f"{name}_forest_{seed}.npz",
        Z / f"{name}_net_{seed}.npz",
    ]
    values = []
    keys = {t["eid"] for t in rows}
    for fn in paths:
        with np.load(fn) as z:
            assert keys == set(z.files), (fn, len(keys), len(z.files))
            values.append({k: mass(z[k]) for k in keys})
    return {e: np.stack([v[e] for v in values]) for e in keys}


def config(i, j, f):
    return dict(base=1 - i - j, forest=i, net=j, share=f)


def blend(g, components, c):
    w = np.array([c[k] for k in ["base", "forest", "net"]])
    assert np.all(w >= 0) and np.isclose(w.sum(), 1)
    s = (w[:, None] * components).sum(0)
    if not c["share"]:
        return s
    return share(g, s, c["share"])


def choose(grid):
    base = grid[0]
    for r in grid:
        r["eligible"] = all(r[k] >= base[k] - 1.0e-10 for k in ["AP", "Hit2", "Recall2"])

    def order(r):
        return tuple(
            round(float(r[k]), 12) for k in ["Both2", "DistinctRecall2", "AP", "Recall2", "base"]
        ) + (-r["share"],)

    winner = max((r for r in grid if r["eligible"]), key=order)
    if winner["Both2"] <= base["Both2"] + 1.0e-10:
        winner = base
    for row in grid:
        row["selected"] = row is winner
    return winner


def tune(name):
    tr = json.loads((F / (name + ".json")).read_text())[0]
    sc = scores(name, "oof", tr)
    collection = []
    for t in tr:
        g = graph(t["s"])
        collection.append((pack(t, g), g, sc[t["eid"]]))
    grid = []
    for i in range(4):
        for j in range(4 - i):
            for f in (0.0, 0.5, 0.95):
                c = config(i / 4, j / 4, f)
                vals = np.stack([measure(p, blend(g, v, c)) for p, g, v in collection])
                grid.append(
                    dict(protocol=name, **c, **dict(zip(MEASURES, np.nanmean(vals, axis=0))))
                )
    win = choose(grid)
    write(R / f"{name}_selection.csv", grid)
    (R / f"{name}_choice.json").write_text(
        json.dumps(win, indent=2, default=lambda x: x.item()) + "\n"
    )
    print(
        name,
        "OOF Both2",
        round(grid[0]["Both2"], 5),
        "->",
        round(win["Both2"], 5),
        "choice",
        list(win.values())[1:5],
        flush=True,
    )


if __name__ == "__main__":
    for name in sys.argv[1:] or PUBLIC:
        tune(name)
