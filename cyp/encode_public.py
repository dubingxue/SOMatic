import json, sys, hashlib
from pathlib import Path
from rdkit import Chem
from encode import encode

if __name__ == "__main__":
    folder = Path("cache")
    smiles = sorted(
        json.loads((folder / "public.json").read_text()),
        key=lambda s: (Chem.MolFromSmiles(s).GetNumAtoms(), s),
    )
    encode({f"z{i:04d}": s for i, s in enumerate(smiles)}, folder, Path(sys.argv[1]))
