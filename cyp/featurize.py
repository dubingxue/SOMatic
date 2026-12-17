"""Encode an ordered SMILES with the same local checkpoint."""
from pathlib import Path
from encode import encode
from rdkit import Chem
import sys

if __name__ == "__main__":
    s = sys.argv[1]
    m = Chem.MolFromSmiles(s)
    if m is None or not 2 <= m.GetNumAtoms() <= 128 or len(Chem.GetMolFrags(m)) != 1:
        raise ValueError("Use one connected molecule with 2 to 128 heavy atoms.")
    encode({"query": s}, Path("cache"), Path(sys.argv[2]))
