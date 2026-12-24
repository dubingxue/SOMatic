"""Template geometry and orthogonal sequence residuals for paired CYP assignment.

The caller supplies an RDKit molecule with heavy atoms in the feature order,
class labels, and local PDB files. No fitted models or substrate data are used
to infer a carbon mapping. Scores from this branch do not reorder the ranker.
"""
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from rdkit import Chem


LIGAND = {"3sn5": "K2B", "4nkw": "PLO", "4nkx": "STR", "2q9f": "C3S",
          "4dvq": "1CA", "4y8w": "STR", "5vbu": "3QZ"}
ORIGINAL = {"7B1": ("3sn5",), "17A1": ("4nkw", "4nkx"), "46A1": ("2q9f",)}
EXPANDED = {**ORIGINAL, "11B1": ("4dvq",), "11B2": ("4dvq",),
            "21A2": ("4y8w", "5vbu")}


def _skeleton(size):
    graph = nx.Graph()
    for ring in ((1, 2, 3, 4, 5, 10), (5, 6, 7, 8, 9, 10),
                 (8, 9, 11, 12, 13, 14), (13, 14, 15, 16, 17)):
        nx.add_cycle(graph, ring)
    branch = [(13, 18), (10, 19), (17, 20), (20, 21), (20, 22), (22, 23),
              (23, 24), (24, 25), (25, 26), (25, 27)]
    graph.add_edges_from((i, j) for i, j in branch if max(i, j) <= size)
    return graph


def _maps(graph):
    """Prefer the longest match. Only terminal C26 and C27 may interchange."""
    for size in (27, 21, 19, 17):
        if len(graph) < size:
            continue
        matcher = nx.algorithms.isomorphism.GraphMatcher(graph, _skeleton(size))
        matches = [{v: k for k, v in match.items()}
                   for match in matcher.subgraph_isomorphisms_iter()]
        if matches:
            if any(len({m[i] for m in matches}) > 1 for i in range(1, min(size, 25) + 1)):
                return []
            return matches
    return []


def distances(pdb_file, entry):
    """Return mean haem Fe–carbon distances in angstroms, starting at C1."""
    ligand = LIGAND[entry.lower()]
    irons, carbons = {}, defaultdict(dict)
    for line in Path(pdb_file).read_text().splitlines():
        if not line.startswith("HETATM") or line[16] not in " A":
            continue
        xyz = np.array([float(line[i:i + 8]) for i in (30, 38, 46)])
        chain, residue, atom = line[21], line[17:20], line[12:16].strip()
        if residue == "HEM" and atom == "FE":
            irons[chain] = xyz
        if residue == ligand and line[76:78].strip() == "C":
            carbons[chain][atom] = xyz
    if not carbons:
        raise ValueError(f"No {ligand} carbons in {entry}")
    profiles = []
    for chain, coords in carbons.items():
        graph = nx.Graph((a, b) for a in coords for b in coords
                         if a < b and 1.20 < np.linalg.norm(coords[a] - coords[b]) < 1.85)
        maps = _maps(graph)
        if chain not in irons or not maps or len(maps[0]) != len(coords):
            raise ValueError(f"Check haem and carbon numbering for {entry} chain {chain}")
        profiles.append([np.mean([np.linalg.norm(coords[m[i]] - irons[chain]) for m in maps])
                         for i in range(1, len(coords) + 1)])
    return np.mean(profiles, axis=0)


def geometry(mol, classes, enzymes, profiles, scale, templates=EXPANDED):
    """Build a row per enzyme, using the training interaction RMS as scale."""
    idx = np.asarray(classes)
    if (idx.shape != (mol.GetNumAtoms(),) or idx.size == 0 or idx.dtype.kind not in "iu"
            or not np.array_equal(np.unique(idx), np.arange(len(np.unique(idx))))
            or not np.isfinite(scale) or scale < 0):
        raise ValueError("Use consecutive zero-based class IDs and a nonnegative scale")
    graph = nx.Graph((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
                     if b.GetBeginAtom().GetAtomicNum() == b.GetEndAtom().GetAtomicNum() == 6)
    matches = _maps(graph)
    counts = np.bincount(idx.astype(int))
    result = np.zeros((len(enzymes), len(counts)))
    if not matches:
        return result
    hydrogens = {a.GetIdx(): a.GetTotalNumHs() for a in mol.GetAtoms()
                 if a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3
                 and a.GetTotalNumHs() > 0}
    for row, enzyme in enumerate(enzymes):
        entries = templates.get(enzyme.upper().removeprefix("CYP"), ())
        if not entries:
            continue
        d = np.mean([profiles[entry] for entry in entries], axis=0)
        if d.ndim != 1 or not d.size or not np.isfinite(d).all():
            raise ValueError("Invalid distance profile")
        values = np.zeros(len(idx))
        for match in matches:
            for carbon, atom in match.items():
                if carbon <= len(d) and atom in hydrogens:
                    weight = np.exp(-0.5 * ((d[carbon - 1] - 4.5) / 1.5) ** 2)
                    values[atom] += weight / np.sqrt(hydrogens[atom]) / len(matches)
        y = np.bincount(idx.astype(int), weights=values) / counts
        y -= y.mean()
        sd = y.std()
        if sd > 1.e-8:
            result[row] = y / sd * scale
    return result


def fuse(shared, geometry, specific):
    """Combine U, G and centred sequence preference R. Return S and R_perp."""
    u, g, r = [np.asarray(x, dtype=float) for x in (shared, geometry, specific)]
    if (u.ndim != 1 or g.ndim != 2 or not g.size or g.shape != r.shape or u.size != g.shape[1]
            or not all(np.isfinite(x).all() for x in (u, g, r))):
        raise ValueError("Use a shared class vector and two finite enzyme-by-class matrices")
    dot = (r * g).sum(axis=1, keepdims=True)
    norm2 = (g * g).sum(axis=1, keepdims=True)
    factor = np.divide(dot, norm2, out=np.zeros_like(dot), where=norm2 > 1.e-12)
    residual = r - g * factor
    return u + g + residual, residual
