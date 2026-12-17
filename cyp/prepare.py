"""Read provenance-pinned SDF records and verify atom index correspondence."""
from zipfile import ZipFile
from collections import Counter, defaultdict
from pathlib import Path
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
import io, json, csv, sys, gzip, hashlib
from encode import sha

F = Path("cache")
tags = ("PRIMARY_SOM", "SECONDARY_SOM", "TERTIARY_SOM")


def key(m):
    return Chem.MolToSmiles(m, isomericSmiles=False)


def sk(m):
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or "ACYCLIC:" + key(m)


def order(m):
    s = Chem.MolToSmiles(m)
    return s, json.loads(m.GetProp("_smilesAtomOutputOrder").replace(",]", "]"))


def write(out, rows):
    with Path(out).open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read_public():
    hashes = {}
    d = defaultdict(dict)
    with ZipFile(F / "public.zip") as z:
        assert z.comment.decode() == "0faa38bbd1665262efb3642a2a3ae0f83c928a49"
        for fn in sorted(x for x in z.namelist() if x.endswith(".sdf")):
            b = z.read(fn)
            en = Path(fn).stem
            hashes[en] = hashlib.sha256(b).hexdigest()
            for i, m in enumerate(Chem.ForwardSDMolSupplier(io.BytesIO(b), removeHs=False)):
                assert m is not None
                for a in m.GetAtoms():
                    a.SetIntProp("_src_idx", a.GetIdx())
                mh = Chem.RemoveHs(m)
                s, perm = order(mh)
                src = [mh.GetAtomWithIdx(k).GetIntProp("_src_idx") for k in perm]
                m2 = Chem.MolFromSmiles(s)
                assert len(src) == m2.GetNumAtoms() and all(
                    m.GetAtomWithIdx(k).GetAtomicNum() == m2.GetAtomWithIdx(j).GetAtomicNum()
                    for j, k in enumerate(src)
                )
                assert all(
                    m2.GetBondBetweenAtoms(
                        src.index(b.GetBeginAtomIdx()), src.index(b.GetEndAtomIdx())
                    )
                    is not None
                    for b in m.GetBonds()
                    if b.GetBeginAtomIdx() in src and b.GetEndAtomIdx() in src
                )
                ann = []
                for prop in tags:
                    sites = m.GetProp(prop).split() if m.HasProp(prop) else []
                    ann.append(sorted(set(src.index(int(k) - 1) for k in sites)))
                assert ann[0] and en not in d[s]
                d[s][en] = dict(row=i + 1, sites=sorted(set(sum(ann, []))), levels=ann)
    assert len(hashes) == 9 and sum(map(len, d.values())) == 2003
    return d, hashes


if __name__ == "__main__":
    d, hs = read_public()
    (F / "public.json").write_text(json.dumps(d))
    (Path("results") / "source_hashes.json").write_text(json.dumps(hs, indent=2))
