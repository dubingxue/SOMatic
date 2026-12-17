"""Identical metric definitions to the previous joint-model evaluation."""
import math
import numpy as np


def metrics(y, s):
    """AP on tied thresholds. Expected Top-k metrics over orders inside each tied block."""
    order = np.argsort(-s, kind="stable")
    labels = y[order]
    v = s[order]
    p = y.sum()
    ends = np.r_[np.nonzero(np.diff(v))[0], len(v) - 1]
    tp = np.cumsum(labels)[ends]
    ap = np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / p
    t = v[1]
    a = y[s > t]
    b = y[s == t]
    n = 2 - len(a)
    hit = 1 if a.sum() else 1 - math.comb(len(b) - int(b.sum()), n) / math.comb(len(b), n)
    found = a.sum() + n * b.mean()
    return (
        float(ap),
        float(y[s == v[0]].mean()),
        float(hit),
        float(found / p),
        float(found - hit) if p == 2 else None,
    )


MEASURES = [
    "AP",
    "Hit1",
    "Hit2",
    "Recall2",
    "Both2",
    "DistinctBoth2",
    "DistinctRecall2",
    "SingleHit2",
    "TwoHit2",
    "TwoRecall2",
    "DistinctHit2",
    "SameBoth2",
]


def pack(t, g):
    n = len(g["idx"])
    labels = []
    for r in t["records"]:
        y = np.zeros(n, int)
        y[r["sites"]] = 1
        p = int(y.sum())
        assert p >= 1 and p == len(r["sites"]) and n >= 2
        distinct = p == 2 and len(set(g["idx"][r["sites"]])) == 2
        use = np.array(
            [
                1,
                1,
                1,
                1,
                p == 2,
                distinct,
                distinct,
                p == 1,
                p == 2,
                p == 2,
                distinct,
                p == 2 and not distinct,
            ]
        )
        labels.append((y, p, use))
    return labels, np.sum([a[2] for a in labels], axis=0)


def expected_random(n, p):
    # Expected AP for a uniformly permuted strict ranking.
    H = sum(1.0 / j for j in range(1, n + 1))
    return (
        H / n + (p - 1) * (n - H) / (n * (n - 1)),
        p / n,
        1 - (n - p) * (n - p - 1) / (n * (n - 1)),
        2 / n,
        2 / (n * (n - 1)),
    )


def measure(package, s):
    labels, counts = package
    total = np.zeros(len(MEASURES))
    if s is not None:
        assert np.isfinite(s).all()
        order = np.argsort(-s, kind="stable")
        strict = np.all(np.diff(s[order]) != 0.0)
        if strict:
            ranks = np.empty(len(order), int)
            ranks[order] = np.arange(1, len(order) + 1)
    for y, p, mask in labels:
        if s is None:
            a, b, c, d, e = expected_random(len(y), p)
        elif strict:
            ix = np.sort(ranks[y > 0])
            a = (np.arange(1, p + 1) / ix).mean()
            b = float(ix[0] == 1)
            c = float(ix[0] <= 2)
            d = (ix <= 2).sum() / p
            e = float(p == 2 and ix[-1] <= 2)
        else:
            a, b, c, d, e = metrics(y, s)
        e = e or 0.0
        total += mask * np.array([a, b, c, d, e, e, d, c, c, d, c, e])
    return np.divide(total, counts, out=np.full_like(total, np.nan), where=counts > 0)
