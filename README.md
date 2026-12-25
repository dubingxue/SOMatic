# SOMatic

**Rank-preserving score fusion for enzyme-specific site assignment in drug metabolism with SOMatic**

SOMatic ranks candidate sites of drug metabolism. We fitted separate models for cytochrome P450 enzymes (CYP), UDP-glucuronosyltransferases (UGT), flavin-containing monooxygenases (FMO) and aldehyde oxidase 1 (AOX1). The CYP model ranks all heavy atoms. For UGT, FMO and AOX1 we evaluated retrieval among the candidate sites supplied by the data source. These lists may reflect product information, which limits comparisons across families.

We evaluated pairwise site assignment and transfer between enzymes within the CYP panel. For two sites on one substrate, SOMatic compares the score gap for one CYP with the corresponding gap for another. For CYPs represented in training, IsoPanel learns substrate propensity and CYP selectivity separately, then fits their sum to the GraftJoint ranking by isotonic regression. This preserves every rank and tie while allowing the score gaps to change. For pairs of unseen enzymes, the model combines predictions from aligned residues and binding-pocket embeddings.

- [CYP models and five-fold workflow](cyp/README.md) include GraftJoint, IsoPanel for known isoforms, and ScaleHalf for one- and two-enzyme holdouts.
- [Residue and pocket fusion](cyp/README.md#residue-and-pocket-fusion) covers agreement weighting and bilinear models trained with complete or partially observed inputs.
- [Family-level ranking](#family-level-ranking) uses a single model for each enzyme family.
- [Steroid templates and sequence residuals](cyp/README.md#steroid-templates-and-sequence-residuals) extend paired assignment to mapped steroid carbons.

The family-level model combines a frozen 768-dimensional Uni-Mol2-84M atom representation with six local Gasteiger charge descriptors and six missing-value indicators, then fits a weighted ExtraTrees classifier.

This repository intentionally contains only the model framework and a traceable description of the data sources. Manuscript files, figures, private curated records, trained checkpoints, benchmark predictions, and external baseline code are not included.

## Family-level ranking

- frozen Uni-Mol2-84M atom representation: 768 dimensions;
- charge context: atomic charge, attached-hydrogen charge, and sum/mean charge at one and exactly two graph hops;
- missing-value indicators: one per charge descriptor;
- predictor: 128-tree ExtraTrees, minimum leaf size 2, square-root feature sampling, Gini criterion, no bootstrap;
- technical seeds: 13, 37, and 71;
- fitting weight: equal total weight per molecular entity, divided equally over its records and candidate atoms;
- separate model per enzyme family; CYP subtype is not an input.

## Install the family-level ranker

```bash
conda env create -f environment.yml
conda activate somatic
```

Uni-Mol2 weights are not redistributed here. Obtain them through the official `unimol_tools` package and its documented model-download mechanism.

## Input format

Prepare:

1. `records.csv`, following `examples/records.example.csv`;
2. `atom_features.npz`, containing arrays `features`, `entity_id`, and `atom_index`. `features` must contain one 768-dimensional frozen Uni-Mol2 vector per atom.

Candidate and positive atom indices are zero-based and semicolon separated. Every positive atom must be present in the candidate set.

## Train

```bash
python -m somatic.train \
  --records records.csv \
  --atom-features atom_features.npz \
  --family CYP \
  --output outputs/cyp_seed13.joblib \
  --seed 13
```

Repeat with seeds 37 and 71. Use `--family UGT`, `FMO`, or `AOX1` to fit the corresponding family-specific model.

## Test the framework

```bash
python -m unittest discover -s tests -v
```

The test uses synthetic frozen atom embeddings and does not download data or model weights.

## Data

See [DATA_SOURCES.md](DATA_SOURCES.md) for source publications, identifiers, access routes, and redistribution boundaries. Historical family-level cohorts require their original record manifests. The separate nine-CYP workflow builds its splits from a pinned public source.

## Scope

Unreported candidate atoms are proxy-zero training targets, not experimentally verified negatives. The public framework reproduces the declared feature construction, weighting, and estimator configuration. The unavailable historical molecular coordinates cannot be regenerated exactly.
