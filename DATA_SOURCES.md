# Data sources and provenance

SOMatic operates on atom-mapped substrate–enzyme records. This repository does not redistribute source-derived labels or structures. Reproduction should preserve each source's original identifiers, stereochemistry, atom mapping, candidate mask, positive-site labels, enzyme family/subtype, and citation.

## Public nine-CYP panel

The [CYP workflow](cyp/README.md) uses the [Zaretzki et al. collection](https://doi.org/10.1021/ci300009z) as distributed by [ATTNSOM](https://github.com/dmis-lab/ATTNSOM/tree/0faa38bbd1665262efb3642a2a3ae0f83c928a49/cyp_dataset). The scripts pin the revision and validate the nine SDF hashes in [source_hashes.json](cyp/source_hashes.json). Hydrogen removal and atom remapping precede evaluation. The primary and union definitions are evaluated separately.

[Protein source manifest](cyp/protein_sources.json) lists the [UniProt](https://www.uniprot.org/) accessions, sequence checksums, [PDB](https://www.rcsb.org/) entries, chains and one-based UniProt indices used for pocket pooling. A native pocket consists of residues with a heavy atom within 8 Å of the haem iron. The alignment anchor is [CYP2C9, PDB 1R9O, chain A](https://www.rcsb.org/structure/1R9O). Alignments use BLOSUM62, gap opening −10 and gap extension −0.5. The native pocket vectors average layer 6 of [ESM-2 t6 8M UR50D](https://github.com/facebookresearch/esm). Obtain model weights from each upstream provider. If a sequence has changed, use the UniProt entry history to recover the sequence matching its checksum.

## Historical evaluation sources

| Name used in SOMatic | Primary source | Persistent identifier | Role |
|---|---|---|---|
| EBoMD2-derived / CyProduct | Tian et al., *Journal of Chemical Information and Modeling* (2021) | DOI: [10.1021/acs.jcim.1c00144](https://doi.org/10.1021/acs.jcim.1c00144) | CYP site-of-metabolism structures and labels |
| AZ120 | Chen et al., *Molecular Pharmaceutics* (2025) | DOI: [10.1021/acs.molpharmaceut.5c00740](https://doi.org/10.1021/acs.molpharmaceut.5c00740) | Exact-site and regional external endpoints; keep endpoints separate |
| PublicSOM (exploratory assembly) | GLORY reference: de Bruyn Kops et al., *Frontiers in Chemistry* (2019) | DOI: [10.3389/fchem.2019.00402](https://doi.org/10.3389/fchem.2019.00402) | Exploratory public-source panel; not an independent benchmark |

The corrected working collection contains CYP, UGT, FMO, and AOX1 records assembled from source publications and databases. Some source records cannot be redistributed under an open repository license. Obtain them from the cited primary sources and respect their terms.

## Representation source

- Uni-Mol2-84M: Ji et al., “Exploring molecular pretraining model at scale,” NeurIPS 2024, DOI [10.52202/079017-1489](https://doi.org/10.52202/079017-1489).
- Feature software used by SOMatic: `unimol_tools` 0.1.4.post1.
- Gasteiger charges: Gasteiger and Marsili, *Tetrahedron* (1980), DOI [10.1016/0040-4020(80)80168-2](https://doi.org/10.1016/0040-4020(80)80168-2).

## Required record manifest

For a numerically auditable reproduction, publish or obtain a versioned manifest with these columns:

- `record_id`, `entity_id`, `source_id`;
- canonical isomeric SMILES and the ordered molecular graph;
- `enzyme_family` and original enzyme label;
- zero-based `candidate_atoms` and `positive_atoms`;
- label-completeness and mapping-status fields;
- substrate/scaffold split and association-group identifiers;
- SHA256 checksums for the record table, split manifest, and frozen atom-feature cache.

All heavy atoms are candidates for CYP. For UGT, FMO, and AOX1, candidate sets follow source-listed potential sites; hydrogen labels are mapped to their attached heavy atom. Do not infer missing non-CYP candidate lists from products without documenting that change.

## Historical reproduction boundary

The public code fixes the model definition, seeds, weighting, feature dimensions, and software environment. Exact reproduction of historical scores additionally depends on the corrected record/split manifest and the frozen Uni-Mol2 feature cache. Historical coordinates and fallback flags were unavailable for some retained cache rows, so a fresh encoder run can reproduce the declared pipeline but is not guaranteed to be bitwise identical to every historical feature row.

## Structural templates

Use the [RCSB Protein Data Bank](https://www.rcsb.org/) legacy PDB coordinate files, saved as lowercase identifiers with a .pdb extension. The implementation reads haem Fe and the specified bound ligand in matching chains.

| Enzyme used for scoring | PDB entries and ligand IDs | Mapping |
|---|---|---|
| CYP7B1 | [3SN5](https://www.rcsb.org/structure/3SN5) K2B | CYP7A1 T104L proxy |
| CYP17A1 | [4NKW](https://www.rcsb.org/structure/4NKW) PLO, [4NKX](https://www.rcsb.org/structure/4NKX) STR | A105L templates |
| CYP46A1 | [2Q9F](https://www.rcsb.org/structure/2Q9F) C3S | Cholesterol sulfate |
| CYP11B2 and CYP11B1 | [4DVQ](https://www.rcsb.org/structure/4DVQ) 1CA | CYP11B2 with deoxycorticosterone, a proxy for CYP11B1 |
| CYP21A2 | [4Y8W](https://www.rcsb.org/structure/4Y8W) STR, [5VBU](https://www.rcsb.org/structure/5VBU) 3QZ | Two bound steroids |

The first three rows define the original set. Average distances over chains within each structure before averaging structures. Carbon numbering transfers the distances to mapped substrate carbons. The distances refer to the template ligand.

## Additional human CYPs and drug examples

The additional-enzyme screen used [P450Rdb](https://doi.org/10.1016/j.jare.2023.10.012) with connectivity checks against [Rhea](https://www.rhea-db.org/) and enzyme–reaction links in [UniProt](https://www.uniprot.org/). These databases share some source publications. Keep the literature extension and historical steroid comparisons separate from the nine-CYP folds.

The four drug examples came from held-out development predictions, with seeds 13, 37 and 71 representing repeated fits. The reported sites were interpreted using Bloomer, Clarke and Chenery (Drug Metab. Dispos. 25, 840–844, 1997) for ropinirole, and the primary studies of [selegiline](https://doi.org/10.2133/dmpk.22.78), [galantamine](https://doi.org/10.1097/00008571-199912000-00001) and [tacrine](https://doi.org/10.1016/S0090-9556(25)06731-5). Tacrine has no scaffold-grouped development prediction. Atom indices depend on each retained structure. For [harman and norharman](https://doi.org/10.1021/tx8002565) remove the shared site C6 before comparing C3 and N2. These retrospective examples are not independent clinical evaluations.
