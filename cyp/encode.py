"""Encode ordered SMILES one molecule at a time to avoid cross-molecule padding."""
import json, gzip, sys, os, hashlib
from pathlib import Path
import numpy as np
from rdkit import Chem
from importlib.metadata import version


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encode(by_entity, folder, weights):
    os.environ["UNIMOL_WEIGHT_DIR"] = str(weights.resolve())
    checkpoint = weights / "modelzoo/84M/checkpoint.pt"
    check = sha(checkpoint)
    assert check == "5b9241630f1cf0b173fb06d1e76096e5daf5f91c3e51b066ba69524dafe60e35"
    import torch

    torch.set_num_threads(2)
    from unimol_tools import UniMolRepr

    model = UniMolRepr(
        model_name="unimolv2", model_size="84m", use_cuda=False, batch_size=1, multi_process=False
    )
    folder.mkdir(parents=True, exist_ok=True)
    model.params["multi_process"] = False
    model.params["batch_size"] = 1
    manifest = []
    ids = sorted(by_entity)
    for j in range(0, len(ids), 16):
        part = ids[j : j + 16]
        st = [by_entity[e] for e in part]

        def path(s):
            return folder / ("one_" + hashlib.sha256(s.encode()).hexdigest() + ".npy")

        need = list(dict.fromkeys(s for s in st if not path(s).is_file()))
        if need:
            with torch.no_grad():
                res = model.get_repr(need, return_atomic_reprs=True)
            assert model.trainer.batch_size == 1
            for k, s in enumerate(need):
                mol = Chem.MolFromSmiles(s)
                ref = [a.GetAtomicNum() for a in mol.GetAtoms()]
                zz = [
                    int(x.item())
                    if hasattr(x, "item")
                    else int(str(x).replace("tensor(", "").rstrip(")"))
                    for x in res["atomic_symbol"][k]
                ]
                assert len(ref) <= 128 and zz == ref
                arr = np.asarray(res["atomic_reprs"][k], dtype=np.float32)
                assert arr.shape == (len(zz), 768) and np.isfinite(arr).all()
                np.save(path(s), arr)
        for e, s in zip(part, st):
            out = path(s)
            arr = np.load(out)
            assert (
                arr.shape == (Chem.MolFromSmiles(s).GetNumAtoms(), 768) and np.isfinite(arr).all()
            )
            manifest.append(dict(entity=e, filename=out.name, sha256=sha(out), atoms=len(arr)))
        print("Encoded", j + len(part), "/", len(ids), flush=True)
    (folder / ("singleton_" + ids[0][:1] + ".json")).write_text(
        json.dumps(
            dict(
                checkpoint=check,
                unimol_tools=version("unimol_tools"),
                torch=version("torch"),
                rdkit=version("rdkit"),
                batch_size=1,
                features=manifest,
            ),
            indent=2,
        )
    )
