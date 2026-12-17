"""Map five-residue windows to the CYP2C9 template and pool native pockets."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.SeqUtils.ProtParamData import kd

AA = "ACDEFGHIKLMNPQRSTVWY"
ACCESSIONS = "P05177 P11509 P20813 P10632 P11712 P33261 P10635 P05181 P08684".split()
SOURCE = json.loads(Path(__file__).with_name("protein_sources.json").read_text())


def aligned(sequences):
    ref = sequences[ACCESSIONS.index("P11712")]
    positions = SOURCE["P11712"]["positions"]
    al = PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -10
    al.extend_gap_score = -0.5
    mat = np.array([[al.substitution_matrix[a, b] for b in AA] for a in AA])
    chem = np.array(
        [
            [
                kd[a],
                float(a in "FWY"),
                float(a in "DE"),
                float(a in "RK"),
                float(a in "STNQ"),
                float(a in "GP"),
                float(a in "ILVM"),
            ]
            for a in AA
        ]
    )
    unit = lambda z: z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    code = unit(np.hstack([unit(mat.astype(float)), unit(chem), np.eye(len(AA))]))
    lookup = {a: z for a, z in zip(AA, code)}
    tokens, valid = [], []
    for seq in sequences:
        a = al.align(ref, seq)[0]
        pos = {}
        for (i, j), (k, l) in zip(*a.aligned):
            for u, v in zip(range(i, j), range(k, l)):
                pos[u + 1] = v + 1
        valid.append([p in pos for p in positions])
        block = []
        for site in positions:
            u = pos.get(site, 0)
            get = lambda j: lookup.get(
                seq[j - 1] if 1 <= j <= len(seq) and u else "-", np.zeros(code.shape[1])
            )
            block.append(
                np.hstack(
                    [
                        get(u),
                        0.55 * get(u - 1),
                        0.55 * get(u + 1),
                        0.35 * get(u - 2),
                        0.35 * get(u + 2),
                        float(not u),
                    ]
                )
            )
        tokens.append(block)
    return np.asarray(tokens), np.asarray(valid)


def sequences(path=None):
    if path:
        records = Path(path).read_text().split(">")[1:]
        fasta = {r.split("|")[1]: "".join(r.splitlines()[1:]) for r in records}
    else:
        fasta = {}
        for a in ACCESSIONS:
            with urlopen(f"https://rest.uniprot.org/uniprotkb/{a}.fasta", timeout=60) as f:
                fasta[a] = "".join(f.read().decode().splitlines()[1:])
    for a in ACCESSIONS:
        if hashlib.sha256(fasta[a].encode()).hexdigest() != SOURCE[a]["sha256"]:
            raise ValueError(f"Sequence version differs for {a}. Check the UniProt history.")
    return [fasta[a] for a in ACCESSIONS]


def build(fasta=None):
    import esm
    import torch
    seqs = sequences(fasta)
    tokens, valid = aligned(seqs)
    net, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    net.eval()
    convert = alphabet.get_batch_converter()
    embeddings = []
    with torch.no_grad():
        for accession, seq in zip(ACCESSIONS, seqs):
            _, _, ids = convert([(accession, seq)])
            h = net(ids, repr_layers=[6])["representations"][6][0]
            # BOS is row zero and the first biological residue is row one.
            embeddings.append(h[SOURCE[accession]["positions"]].mean(0).numpy())
    Path("cache").mkdir(exist_ok=True)
    np.savez("cache/protein.npz", accessions=ACCESSIONS, tokens=tokens, valid=valid,
             pockets=np.stack(embeddings))


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fasta", help="Local UniProt multi-FASTA in sp|ACCESSION| format")
    build(cli.parse_args().fasta)
