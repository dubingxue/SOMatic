"""Replay a fitted model without access to any site labels. Run featurize.py first."""
import sys, json, argparse, joblib
import numpy as np
from rdkit import Chem
from baseline import predict, inputs
from local_rank import F, Z, R, seeds, descriptors, mass, predict_forest, share
from neural_rank import predict_nn
from tune_rank import blend


def predict_smiles(s, protocol="deployment"):
    mol = Chem.MolFromSmiles(s)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or not 2 <= mol.GetNumAtoms() <= 128:
        raise ValueError("Use one connected molecule with 2–128 heavy atoms")
    c = json.loads((R / f"{protocol}_choice.json").read_text())
    assert c["protocol"] == protocol and c["selected"]
    w = {key: c[key] for key in ["base", "forest", "net", "share"]}
    u, q = inputs(s)
    rows = [dict(eid="q", s=s)]
    g = descriptors(s, u, q)
    data = {"q": g}
    arrays = []
    for seed in seeds:
        base = joblib.load(F / f"{protocol}_model_{seed}.joblib")
        b = mass(predict(base, rows, {s: (u, q)})["q"])
        forest = joblib.load(Z / f"{protocol}_forest_{seed}.joblib")
        f = mass(predict_forest(forest, rows, data)["q"])
        net = joblib.load(Z / f"{protocol}_net_{seed}.joblib")
        n = mass(predict_nn(net, rows, data)["q"])
        components = np.stack([b, f, n])
        raw = blend(g, components, dict(c, share=0.0))
        score = blend(g, components, c)
        arrays.append(np.stack([b, f, n, raw, score]))

    def top(x):
        return np.argsort(-x, kind="stable")[:2].tolist()

    avg = np.mean(arrays, axis=0)
    assert np.allclose(avg.sum(axis=1), 1.0)
    atoms = []
    for i in np.argsort(-avg[-1], kind="stable"):
        a = mol.GetAtomWithIdx(int(i))
        atoms.append(
            dict(
                index=int(i),
                element=a.GetSymbol(),
                symmetry_class=int(g["idx"][i]),
                base=avg[0, i],
                forest=avg[1, i],
                net=avg[2, i],
                unshared=avg[3, i],
                sharing_delta=avg[4, i] - avg[3, i],
                score=avg[4, i],
                top2_votes=sum(int(i) in top(x[-1]) for x in arrays),
            )
        )
    return dict(
        smiles=s,
        indices="zero-based heavy atoms in parsed input order",
        protocol=protocol,
        weights=w,
        top2=top(avg[-1]),
        baseline_top2=top(avg[0]),
        tied_cutoff=bool((avg[-1] >= np.sort(avg[-1])[-2]).sum() > 2),
        seeds=[dict(seed=k, top2=top(v[-1]), scores=v[-1].tolist()) for k, v in zip(seeds, arrays)],
        atoms=atoms,
        interpretation="Mean of normalized model scores. Higher ranks indicate prioritized atoms, not calibrated activity.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("smiles")
    p.add_argument(
        "--protocol", default="deployment", choices=["deployment", "public_scaffold"]
    )
    args = p.parse_args()
    print(json.dumps(predict_smiles(args.smiles, args.protocol), indent=2, allow_nan=False))
