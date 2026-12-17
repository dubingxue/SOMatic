"""Inference only. Every available option uses the original CYP first-place decision."""
import argparse, json
import numpy as np
from guard_scores import NAMES, SAFE, rank_scores
from guard_transport import transfer
from guard_model import MODEL, enrich
from joint_scores import old_models, seeds, load, ENZ, IX, keyname
from joint_net import make_data, predict_net, restore
from predict_rank import predict_smiles

DEFAULT = "GraftJoint"


def infer(s):
    prev = predict_smiles(s, "deployment")
    p = np.mean([z["scores"] for z in prev["seeds"]], axis=0)
    g = enrich(s)
    x = make_data(s)
    m = load(MODEL / "deployment.npz")
    m.update(load(MODEL / "deployment_graph.npz"))
    nets = [
        np.mean([predict_net(x, *restore("deployment", seed, k)) for seed in seeds], axis=0)
        for k in ["joint", "ordinary"]
    ]
    out, parts = rank_scores(g, old_models("deployment"), m, p, *nets)
    adjusted, alpha = transfer(out[0], parts["joint"])
    out[NAMES.index(DEFAULT)] = adjusted
    parts["scale"] = alpha
    parts["classes"] = g["idx"]
    return out, parts, sorted(prev["atoms"], key=lambda a: a["index"])


def best(q):
    return np.argsort(-q, kind="stable")[:2].tolist()


def render(s, names, model, outputs):
    if model not in SAFE + ["Previous"]:
        raise ValueError("Unsupported first-position policy")
    pred, parts, atoms = outputs
    results = []
    for enzyme in names or ENZ:
        en = keyname(enzyme)
        known = en in IX
        if known:
            k = IX[en]
            q = pred[NAMES.index(model), k]
            ref = pred[0, k]
        else:
            q = ref = parts["prior"]
        old_top = np.flatnonzero(ref == ref.max()).tolist()
        assert old_top == np.flatnonzero(q == q.max()).tolist()
        order = best(q)
        old = best(ref)
        assert order[0] == old[0]
        details = []
        for idx in np.argsort(-q, kind="stable"):
            j = int(idx)
            details.append(
                dict(
                    index=j,
                    element=atoms[j]["element"],
                    symmetry_class=int(parts["classes"][j]),
                    rank_score=float(q[j]),
                    reference_score=float(ref[j]),
                    pooled_score=float(parts["prior"][j]),
                    joint_score=float(parts["joint"][k, j]) if known else None,
                    completion_shift=float(parts["conditional_logit"][k, j]) if known else None,
                    graph_support=float(parts["support"][k, j]) if known else None,
                )
            )
        results.append(
            dict(
                enzyme=enzyme,
                known=known,
                policy=model if known else "Pooled",
                top2=order,
                original_top2=old,
                top_block=old_top,
                top1_preserved=True,
                first_score_preserved=bool(q.max() == ref.max()),
                tail_weight=float(parts["scale"][k]) if known and model == DEFAULT else None,
                second_changed=order[1] != old[1],
                cutoff_tie=bool((q >= q[order[1]]).sum() > 2),
                atoms=details,
            )
        )
    return dict(
        smiles=s,
        policy=model,
        reference="Previous (locked HalfMix)",
        interpretation="Zero-based heavy atoms in parsed input order. Ties shown in input order. Scores represent within-molecule priorities. GraftJoint fixes the reference winner and its score. Completion shifts and graph support are diagnostics of separate model variants, not probabilities.",
        results=results,
    )


def query(s, names, model=DEFAULT):
    return render(s, names, model, infer(s))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("smiles")
    ap.add_argument("enzymes", nargs="*")
    ap.add_argument("--model", choices=SAFE + ["Previous"], default=DEFAULT)
    a = ap.parse_args()
    print(json.dumps(query(a.smiles, a.enzymes, a.model), allow_nan=False, indent=2))
