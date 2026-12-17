"""Estimate a CYP graph on training annotations and coordinate two-atom sets in one parallel step."""
from itertools import combinations
import json, sys
import numpy as np
from guard_model import MODEL
from joint_cyp import E, IX, PUBLIC, F, spec, training_labels
from tune_rank import graph


def kernel(rows, src):
    counts = np.zeros((E, E))
    overlap = counts.copy()
    for t in rows:
        if len(t["records"]) < 2:
            continue
        labels = training_labels(t, src, graph(t["s"]))
        wt = 2.0 / (len(labels) * (len(labels) - 1))
        for (a, x, y), (b, u, v) in combinations(labels, 2):
            score = 0.6 * len(x & u) / len(x | u) + 0.4 * len(y & v) / len(y | v)
            for i, j in [(a, b), (b, a)]:
                counts[i, j] += wt
                overlap[i, j] += wt * score
    mu = overlap.sum() / counts.sum()
    sim = (overlap + 3 * mu) / (counts + 3)
    np.fill_diagonal(sim, 0)
    return dict(counts=counts, similarity=sim, kernel=sim / sim.sum(1, keepdims=True))


def update(first, joint, K):
    """Expected overlap of the proposed unordered atom pair with another CYP's pair."""
    n = joint.shape[-1]
    one = np.eye(n)[first]
    q = joint * (1 - one)
    q /= np.maximum(1e-200, q.sum(1, keepdims=True))
    # A peer with the same winner must select our second. A peer with
    # a different winner must select our first, and its winner must be our second.
    result = (K * (one @ one.T)) @ q + (K * (one @ q.T)) @ one
    return np.clip(result, 0, 1)


def train_graph(name, src):
    tr, te = spec(name)
    assert not {x["eid"] for x in tr} & {x["eid"] for x in te}
    d = kernel(tr, {t["s"]: src[t["s"]] for t in tr})
    np.savez_compressed(MODEL / (name + "_graph.npz"), **d)
    print(
        name,
        round(d["counts"].sum() / 2),
        np.round(d["similarity"][np.triu_indices(E, 1)].min(), 3),
        np.round(d["similarity"].max(), 3),
        flush=True,
    )


if __name__ == "__main__":
    src = json.loads((F / "public.json").read_text())
    for name in sys.argv[1:] or PUBLIC + ["deployment"]:
        train_graph(name, src)
