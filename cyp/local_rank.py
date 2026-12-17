"""Local and contextual ranking inputs. Uses no annotated position or enzyme at prediction."""
from pathlib import Path
import hashlib, json
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, rdPartialCharges
from sklearn.ensemble import ExtraTreesRegressor
from baseline import inputs, charge, transform
from sklearn.preprocessing import StandardScaler
from split import digest

F = Path("cache")
P = Path("performance")
Z = P / "intermediate"
R = P / "reports"
seeds = (13, 37, 71)


def sym_graph(m):
    ranks = np.array(Chem.CanonicalRankAtoms(m, breakTies=False, includeChirality=True))
    _, inv, size = np.unique(ranks, return_inverse=True, return_counts=True)
    return inv, size


def descriptors(s, U, q):
    m = Chem.MolFromSmiles(s)
    n = m.GetNumAtoms()
    idx, counts = sym_graph(m)
    D = Chem.GetDistanceMatrix(m)
    A = (D == 1).astype("float32")
    atoms = list(m.GetAtoms())
    Znum = np.array([a.GetAtomicNum() for a in atoms])
    H = np.array([a.GetTotalNumHs() for a in atoms])
    arom = np.array([a.GetIsAromatic() for a in atoms])
    ring = np.array([a.IsInRing() for a in atoms])
    deg = np.array([a.GetDegree() for a in atoms])
    flags = np.stack(
        [Znum == k for k in (6, 7, 8, 16, 15, 9, 17, 35, 53)]
        + [
            Znum != 6,
            H == 0,
            H == 1,
            H == 2,
            H == 3,
            arom,
            ring,
            arom & (Znum == 6),
            ~arom & (Znum == 6),
            deg == 1,
            deg == 2,
            deg >= 3,
        ],
        1,
    ).astype("float32")
    q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0).clip(-2, 2)
    cr = np.asarray(rdMolDescriptors._CalcCrippenContribs(m))
    tpsa = np.asarray(rdMolDescriptors._CalcTPSAContribs(m))
    area = np.asarray(rdMolDescriptors._CalcLabuteASAContribs(m)[0])
    bond = np.zeros((n, 4))
    for a in atoms:
        j = a.GetIdx()
        for b in a.GetBonds():
            bond[j, [1.0, 1.5, 2.0, 3.0].index(b.GetBondTypeAsDouble())] += 1
    local = np.column_stack(
        [
            flags,
            q,
            cr,
            tpsa,
            area,
            bond,
            H,
            deg,
            counts[idx],
            [a.GetFormalCharge() for a in atoms],
            [int(a.GetHybridization()) for a in atoms],
            [a.GetNumRadicalElectrons() for a in atoms],
            D.mean(1),
            D.max(1),
            D.max(1) / (1 + D.max()),
            np.full(n, n),
            np.full(n, D.max()),
        ]
    )
    # Counts of atom types and charge context in successive shells.
    blocks = [local]
    for h in (1, 2, 3):
        B = (D == h).astype(float)
        blocks += [B @ flags, B @ np.column_stack([q[:, :2], cr, tpsa, H]), B.sum(1)]
    # Atom roles from local connectivity. All heavy atoms remain candidates.
    carbon = Znum == 6
    withH = H > 0
    saturated = bond[:, 0] == deg
    roles = np.column_stack(
        [
            carbon & withH & saturated & (A @ arom > 0),
            carbon & withH & saturated & (A @ (Znum == 7) > 0),
            carbon & withH & saturated & (A @ (Znum == 8) > 0),
            carbon & withH & saturated & (A @ (Znum == 16) > 0),
            carbon & withH & arom,
            carbon & withH & saturated & (H == 3),
            carbon & withH & saturated & (H == 2),
            (Znum == 7) & (H == 0),
            carbon & withH & ~saturated,
            carbon & ~withH,
            (Znum == 16) & (deg <= 2),
        ]
    )
    blocks += [roles, A @ roles]
    desc = np.column_stack(blocks).astype("float32")
    env = np.column_stack(
        [U, U - U.mean(0), A @ U / np.maximum(1, A.sum(1, keepdims=True))]
    ).astype("float32")
    assert np.isfinite(desc).all() and np.isfinite(env).all()
    return dict(desc=desc, env=env, idx=idx, size=counts)


def features(s):
    u, q = inputs(s)
    return descriptors(s, u, q)


def targets(t, n):
    y = np.zeros((len(t["records"]), n), np.float32)
    for k, r in enumerate(t["records"]):
        y[k, r["sites"]] = 1.0
    return y


def forest_x(g):
    # Centering emphasizes different atom environments within the same scaffold.
    return np.column_stack([g["desc"], g["env"][:, :768], g["env"][:, 768:1536:4]])


def train_forest(tr, data, seed):
    X = []
    Y = []
    W = []
    for row in tr:
        g = data[row["eid"]]
        X.append(forest_x(g))
        n = len(g["idx"])
        Y.append(targets(row, n).mean(0))
        W.extend([1.0 / n] * n)
    estimator = ExtraTreesRegressor(
        n_estimators=192,
        min_samples_leaf=2,
        max_features=36,
        bootstrap=False,
        n_jobs=2,
        random_state=seed,
    )
    estimator.fit(np.vstack(X), np.concatenate(Y), sample_weight=np.asarray(W))
    return estimator


def predict_forest(model, rows, data):
    blocks = [forest_x(data[t["eid"]]) for t in rows]
    res = model.predict(np.vstack(blocks))
    return dict(
        zip((t["eid"] for t in rows), np.split(res, np.cumsum(list(map(len, blocks)))[:-1]))
    )


def mass(s):
    a = np.asarray(s, float).clip(min=0)
    return a / a.sum() if a.sum() > 0 else np.full(len(a), 1 / len(a))


def share(g, s, f):
    val = mass(s)
    avg = np.bincount(g["idx"], weights=val) / g["size"]
    return val * (1 - f) + avg[g["idx"]] * f
