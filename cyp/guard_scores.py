"""Candidate policies for the tail. Only research comparators can move the winner."""
import numpy as np
from guard_model import corrections
from guard_graph import update
from joint_scores import ARMS, predict_matrix

ORIGINAL = [
    "Previous",
    "PreviousFree",
    "Consensus",
    "Joint",
    "FourWay",
    "PriorJoint",
    "Neural",
    "LinearMix",
    "Second",
]
SAFE = [
    "GraftFree",
    "GraftJoint",
    "GraftFour",
    "GraftPrior",
    "GraftNeural",
    "GraftLinear",
    "Standalone",
    "NoAnchor",
    "NoAux",
    "Shared",
    "Shuffle",
    "Deviation",
    "Complete",
    "Conservative",
]
FOLLOW = ["Coordinated", "Uniform", "Half", "Common", "Agree", "JointDeviation", "JointComplete"]
SAFE += FOLLOW
NAMES = ORIGINAL + SAFE + ["Agile", "Repair"]


def protect(ref, candidate):
    """Map tail scores monotonically into [0, 1] and place the original top tie at 2."""
    r = np.asarray(ref)
    x = np.asarray(candidate)
    assert np.all(np.isfinite(x)) and np.all(x >= 0)
    top = r == r.max(-1, keepdims=True)
    tail = np.where(top, 0.0, x)
    scale = np.maximum(tail.max(-1, keepdims=True), 1.0e-250)
    out = np.where(top, 2.0, tail / scale)
    out = out / out.sum(-1, keepdims=True)
    assert np.all((out == out.max(-1, keepdims=True)) == top)
    return out


def rank_scores(g, old, model, base, net, ordinary):
    mat, parts = predict_matrix(g, old, base, net, ordinary)
    orig = {k: mat[ARMS.index(k)] for k in ORIGINAL}
    reference = orig["Previous"]
    p = parts["prior"]
    first = reference.argmax(-1)
    x = {}
    for i in np.unique(first):
        sub = corrections(g, p, i, model)
        for k, v in sub.items():
            if k not in x:
                x[k] = np.zeros_like(reference)
            x[k][first == i] = np.broadcast_to(v, reference.shape)[first == i]
    four = orig["FourWay"]

    def mix(k):
        return np.sqrt(four * p * np.exp(x[k]))

    full = mix("full")
    graft = {
        a: orig[b]
        for a, b in zip(
            SAFE[:6], ["PreviousFree", "Joint", "FourWay", "PriorJoint", "Neural", "LinearMix"]
        )
    }
    graft.update(
        Standalone=p * np.exp(x["full"]),
        NoAnchor=mix("noanchor"),
        NoAux=mix("ordinary"),
        Shared=mix("shared"),
        Shuffle=mix("shuffle"),
        Deviation=mix("delta"),
        Complete=full,
    )
    ordered = protect(reference, np.stack(list(graft.values())))
    d = {**orig, **dict(zip(graft, ordered))}

    def next_index(q):
        return np.argsort(-q, kind="stable")[:, 1]

    agree = next_index(d["Complete"]) == next_index(d["GraftFour"])
    d["Conservative"] = np.where(agree[:, None], d["Complete"], reference)
    wins = np.stack([orig[k] for k in ["FourWay", "LinearMix", "Neural"]])
    unique = (wins == wins.max(-1, keepdims=True)).sum(-1) == 1
    match = (wins.argmax(-1) == wins[0].argmax(-1)).all(0) & unique.all(0)
    joint = orig["Joint"]
    K = model["kernel"]
    support = update(first, joint, K)
    uniform = update(first, joint, (1 - np.eye(len(K))) / (len(K) - 1))
    new = {
        "Coordinated": joint * np.exp2(support),
        "Uniform": joint * np.exp2(uniform),
        "Half": joint * np.exp2(0.5 * support),
        "Common": mat[ARMS.index("Blind")],
    }
    same = next_index(d["GraftLinear"]) == next_index(d["GraftNeural"])
    new["Agree"] = np.where(same[:, None], joint, reference)
    new["JointDeviation"] = np.sqrt(joint * p * np.exp(x["delta"]))
    new["JointComplete"] = np.sqrt(joint * p * np.exp(x["full"]))
    assert list(new) == FOLLOW
    d.update(zip(FOLLOW, protect(reference, np.stack(list(new.values())))))
    d["Agile"] = protect(np.where(match[:, None], four, reference), full)
    alt = orig["Consensus"]
    leader = alt.argmax(1)
    move = (leader != first) & (joint.argmax(1) == leader) & (orig["LinearMix"].argmax(1) == leader)
    for q in [alt, joint, orig["LinearMix"], reference]:
        move &= (q == q.max(1, keepdims=True)).sum(1) == 1
    d["Repair"] = protect(np.where(move[:, None], alt, reference), joint)
    assert list(d) == NAMES
    z = np.stack(list(d.values()))
    assert np.isfinite(z).all() and np.allclose(z.sum(-1), 1.0)
    return (
        z,
        dict(
            prior=p,
            conditional_logit=x["full"],
            enzyme_logit=x["delta"],
            shared_logit=x["shared"],
            joint=joint,
            support=support,
            four=four,
            agreement=agree,
            tail_proposal=full,
        ),
    )
