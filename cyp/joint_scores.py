"""Prediction-only path for all ablations. No record labels enter these functions."""
from joint_cyp import *
from cyp_exact import reorder

ARMS = [
    "Previous",
    "Pooled",
    "Standard",
    "Consensus",
    "Linear",
    "LinearTilt",
    "Shuffle",
    "Standard60",
    "LinearMix",
    "Ordinary",
    "Neural",
    "Blind",
    "Joint",
    "NoProjection",
    "JointLocked",
    "Conservative",
    "NoAux",
    "NoLinear",
    "PriorJoint",
    "PriorTilt",
    "PriorOrdinary",
    "PriorNeural",
    "Residual",
    "FourWay",
    "PreviousFree",
    "Second",
    "ResidualLocked",
]


def old_models(name):
    return load(MODELS / f"{name}.npz"), load(MODELS / f"{name}_exact.npz"), load(M / f"{name}.npz")


def normalized(x):
    return x / x.sum(-1, keepdims=True)


def locked(prior, s, requirements=()):
    rank = np.argsort(-prior, kind="stable")
    a, b = rank[:2]
    out = np.broadcast_to(prior, s.shape).copy()
    if len(rank) > 2 and prior[b] == prior[rank[2]]:
        return out
    swap = s[:, b] > s[:, a]
    for h in requirements:
        swap &= h[:, b] > h[:, a]
    out[swap, a] = prior[b]
    out[swap, b] = prior[a]
    return out


def conservative(prior, proposal, components):
    # Exact sequence of adjacent swaps. A reversal must be supported by every component.
    result = np.broadcast_to(prior, proposal.shape).copy()
    rank0 = np.argsort(-prior, kind="stable")
    if len(rank0) > 2 and prior[rank0[1]] == prior[rank0[2]]:
        return result
    for e in range(len(proposal)):
        ranking = rank0.copy()
        for j in range(1, len(ranking)):
            k = j
            while k:
                a, b = ranking[k - 1 : k + 1]
                if proposal[e, b] <= proposal[e, a] or not all(
                    h[e, b] > h[e, a] for h in components
                ):
                    break
                ranking[k - 1], ranking[k] = b, a
                k -= 1
        result[e, ranking] = prior[rank0]
    return result


def predict_matrix(g, old, prior, neural, ordinary):
    base, conditional, model = old
    h = exact_shifts(g, base, conditional)
    linear, standard, null = signals(g, model)
    freq = model["freq"]
    prior = mass(prior)
    pi = mass(0.6 * prior + 0.4 * neural[0])
    alt = mass(0.6 * prior + 0.4 * ordinary[0])
    n = neural[1:]
    o = ordinary[1:]
    prefs = 0.5 * n + 0.25 * (linear + standard)
    aff = np.stack(
        [
            linear,
            null,
            standard,
            0.5 * (linear + standard),
            o,
            n,
            prefs,
            0.5 * o + 0.25 * (linear + standard),
            0.5 * n + 0.5 * standard,
        ]
    )
    margins = np.stack([prior, prior, prior, prior, alt, pi, pi, alt, pi])
    pr = project(aff, np.broadcast_to(freq, (len(aff), E)), margins)
    assert np.max(abs(pr.transpose(0, 2, 1) @ freq - margins)) < 1.0e-8
    shared = np.broadcast_to(prior, (E, len(prior)))
    half = normalized(prior * np.exp(0.5 * h["HalfMix"]))
    d = dict(
        Previous=locked(prior, half),
        Pooled=shared,
        Standard=locked(prior, prior * np.exp(0.5 * h["Unpaired"])),
        Consensus=locked(prior, half, (h["Conditional"], h["Unpaired"])),
        Linear=pr[0],
        LinearTilt=normalized(prior * np.exp(linear)),
        Shuffle=pr[1],
        Standard60=pr[2],
        LinearMix=pr[3],
        Ordinary=pr[4],
        Neural=pr[5],
        Blind=np.broadcast_to(pi, shared.shape),
        Joint=pr[6],
        NoProjection=normalized(pi * np.exp(prefs)),
        JointLocked=locked(prior, pr[6]),
        Conservative=conservative(prior, pr[6], (linear, standard, n)),
        NoAux=pr[7],
        NoLinear=pr[8],
    )
    # Later fixed-prior comparisons.
    pair = 0.5 * h["HalfMix"]
    residual = 0.5 * pair + 0.25 * n
    extra = np.stack(
        [
            prefs,
            0.5 * o + 0.25 * (linear + standard),
            0.5 * n,
            residual,
            0.25 * (0.5 * h["Conditional"] + standard + linear + 0.5 * n),
        ]
    )
    update = project(
        extra,
        np.broadcast_to(freq, (len(extra), E)),
        np.broadcast_to(prior, (len(extra), len(prior))),
    )
    assert np.max(abs(update.transpose(0, 2, 1) @ freq - prior)) < 1e-8
    # Keep the consensus winner and use the residual proposal for the remaining order.
    second = update[3].copy()
    top = d["Consensus"].argmax(1)
    for i, j in enumerate(top):
        order = np.argsort(-second[i], kind="stable")
        ranks = np.r_[j, order[order != j]]
        second[i, ranks] = np.sort(prior)[::-1]
    d.update(
        PriorJoint=update[0],
        PriorTilt=normalized(prior * np.exp(prefs)),
        PriorOrdinary=update[1],
        PriorNeural=update[2],
        Residual=update[3],
        FourWay=update[4],
        PreviousFree=half,
        Second=second,
        ResidualLocked=locked(prior, update[3]),
    )
    assert list(d) == ARMS
    all_p = np.stack(list(d.values()))
    assert np.isfinite(all_p).all() and np.allclose(all_p.sum(2), 1.0, atol=2.0e-8)
    return (
        all_p,
        dict(
            prior=prior,
            margin=pi,
            linear=linear,
            standard=standard,
            neural=n,
            affinity=prefs,
            residual=residual,
            paired=pair,
            weights=freq,
        ),
    )


def predictions(g, old, priors, neural, ordinary):
    # Last index is the deployment rule, averaging inputs before allocation.
    arr = []
    for idx in range(4):

        def one(x):
            return x[idx] if idx < 3 else x.mean(0)

        p, _ = predict_matrix(g, old, one(priors), one(neural), one(ordinary))
        arr.append(p)
    return np.stack(arr)
