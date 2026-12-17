"""Five scaffold folds. Fit models before inspecting any test site labels."""
import os
for variable in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from collections import defaultdict
from itertools import combinations
import csv
import json
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from outer_folds import PUBLIC
from guard_transport import transfer
from joint_cyp import spec
from isopanel import atom, collapse, digest, ENZ, IX, E
import isopanel as panel
import scalehalf as transfer_model


def contrasts(s, ann, target=()):
    """One observation per eligible enzyme pair. Give equal weight to each exclusive site pair."""
    for e, f in combinations(sorted(ann), 2):
        if not set(target) <= {e, f}:
            continue
        left, right = sorted(ann[e] - ann[f]), sorted(ann[f] - ann[e])
        if left and right:
            d = (s[e, left] - s[f, left])[:, None] - (s[e, right] - s[f, right])[None, :]
            hit = (d > 1e-10).astype(float) + 0.5 * (np.abs(d) <= 1e-10)
            yield hit.mean(), np.logaddexp(0, -d).mean()


def measure(name, t, src, g, arm, z, held=(), drop=False, raw=None):
    for level in ("primary", "all"):
        ann = {}
        for r in t["records"]:
            e = IX[r["en"]]
            if drop and e == IX["3A4"]:
                continue
            ids = r["sites"] if level == "all" else src[t["s"]][r["en"]]["levels"][0]
            ann[e] = set(g["idx"][ids])
        obs = list(contrasts(z, ann, held))
        if obs:
            accuracy, loss = np.mean(obs, axis=0)
            if raw is not None:
                loss = np.mean(list(contrasts(raw, ann, held)), axis=0)[1]
            yield dict(fold=name, substrate=t["eid"], group=digest(t["g"]), arm=arm,
                       held="|".join(ENZ[e] for e in held), level=level,
                       pairs=len(obs), accuracy=accuracy, loss=loss)


def known(name, tr, te, data, src):
    tests = [data[digest(t["s"])] for t in te]
    with np.load(Path("guarded/work") / (name + ".npz")) as f:
        names = list(f["_arms"])
        if names[0] != "Previous":
            raise ValueError("Unexpected reference layout")
        for t, g, logits in zip(te, tests, panel.train(tr, data, tests)):
            mat = f[t["eid"]][-1]
            ref, _ = transfer(mat[0], mat[names.index("Joint")])
            new = panel.rescore(ref, logits, g["idx"])
            for model, z in (("GraftJoint", np.log(np.maximum(ref, 1e-100))), ("IsoPanel", new)):
                yield from measure(name, t, src, g, model, collapse(z, g["idx"]))


def purge(tr, te):
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    def encode(t):
        return fp.GetFingerprint(Chem.MolFromSmiles(t["s"]))
    refs = [encode(t) for t in te]
    return [t for t in tr if max(DataStructs.BulkTanimotoSimilarity(encode(t), refs)) < 0.40]


def unseen(name, tr, te, data, src, count, drop, balance, targets):
    tr = purge(tr, te)
    proteins = transfer_model.load_features()
    extra = {IX["3A4"]} if drop else set()
    for held in combinations(sorted(set(range(E)) - extra), count):
        if targets and set(held) != targets:
            continue
        p = transfer_model.design(tr, data, src, set(held) | extra)
        if p["meta"]["excluded_labels"] or set(p["keep"]) & set(held):
            raise RuntimeError("Held labels reached training")
        m = transfer_model.train(p, proteins, balance)
        forest = transfer_model.anchor(p) if count == 1 else None
        for t in te:
            if not set(held) <= {IX[r["en"]] for r in t["records"]}:
                continue
            g = data[digest(t["s"])]
            raw, residues, pockets = transfer_model.predict(p, m, g, held)
            if not np.allclose(raw, residues.sum(2).T + pockets):
                raise ArithmeticError("Component mismatch")
            z = raw if count == 2 else transfer_model.protect(forest, g, raw)
            arm = "Balanced" if balance else "ScaleHalf"
            yield from measure(name, t, src, g, arm, z, held, drop, raw)


def summarize(rows, mode):
    for level in ("primary", "all"):
        for arm in sorted({r["arm"] for r in rows}):
            by = defaultdict(list)
            for r in rows:
                if r["arm"] == arm and r["level"] == level:
                    by[r["held"] if mode == "one" else r["substrate"]].append([r["accuracy"], r["loss"]])
            if by:
                avg = np.mean([np.mean(v, axis=0) for v in by.values()], axis=0)
                print(level, arm, "groups", len(by), "accuracy, loss", avg, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["known", "one", "pair"])
    cli.add_argument("--fold", choices=PUBLIC)
    cli.add_argument("--held", nargs="+", choices=ENZ)
    cli.add_argument("--drop-3a4", action="store_true")
    cli.add_argument("--balance", action="store_true")
    a = cli.parse_args()
    count = dict(known=0, one=1, pair=2)[a.mode]
    targets = {IX[e] for e in a.held or []}
    if a.held and (len(a.held) != count or len(targets) != count or (a.drop_3a4 and "3A4" in a.held)):
        cli.error("Invalid held CYP selection")
    if not count and (a.balance or a.drop_3a4):
        cli.error("Transfer options require one or pair")
    src = json.loads(Path("cache/public.json").read_text())
    data = {digest(s): atom(s) for s in sorted(src)}
    rows = []
    for name in [a.fold] if a.fold else PUBLIC:
        tr, te = spec(name)
        if {t["g"] for t in tr} & {t["g"] for t in te}:
            raise ValueError("Scaffold overlap")
        if count:
            rows.extend(unseen(name, tr, te, data, src, count, a.drop_3a4, a.balance, targets))
        else:
            rows.extend(known(name, tr, te, data, src))
        print(name, len(rows), "cumulative observations", flush=True)
    if not rows:
        cli.exit(0, "No eligible site pairs in the requested fold(s).\n")
    stem = "_".join([a.mode, a.fold or "cv"] + sorted(a.held or []))
    stem += ("_no3" if a.drop_3a4 else "") + ("_balanced" if a.balance else "")
    Path("results").mkdir(exist_ok=True)
    with (Path("results") / (stem + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, a.mode)
