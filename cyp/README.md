# Assigning metabolic sites to CYP isoforms

The public panel comprises nine human CYP isoforms. The assignment task asks which of two annotated sites goes with which enzyme on the same substrate. With no enzyme-specific scores the two assignments tie. Scores do not estimate substrate activity or reaction rates.

## Set up

Run the commands below in this directory, using a fresh checkout. The two environments isolate the software used to generate frozen inputs from the software used for fitting. Use CPU execution and run each command to completion. Leave Python assertions enabled.

    python3.10 -m venv fit-env
    python3.9 -m venv enc-env
    fit-env/bin/python -m pip install -r requirements-fit.txt
    enc-env/bin/python -m pip install -r requirements-encoder.txt
    fit-env/bin/python -m unittest -v test_cyp

The tests use synthetic arrays. For the public workflow obtain the pinned checkpoint and data under their respective terms. See [data sources](../DATA_SOURCES.md).

    mkdir -p weights/modelzoo/84M
    curl -fL https://huggingface.co/dptech/Uni-Mol2/resolve/bf37d253c0f5ac61f468137eb00059978a104ff0/modelzoo/84M/checkpoint.pt -o weights/modelzoo/84M/checkpoint.pt
    fit-env/bin/python make_reference.py --encoder enc-env/bin/python --weights weights

The preparation script downloads the pinned ATTNSOM revision unless cache/public.zip already exists. It verifies checksums and atom order, builds five scaffold folds, encodes the substrates and trains the GraftJoint reference. It uses three technical seeds, 13, 37 and 71. The deployment fit uses the full panel and stays separate from held-out predictions. Only load trusted, locally fitted joblib models. Use a new cache when changing versions or checkpoints.

## IsoPanel for known enzymes

    fit-env/bin/python evaluate.py known

The two atom encoders in [isopanel.py](isopanel.py) learn a shared propensity and a centred CYP-specific deviation. The latter compares site pairs within substrates. Both use pooled features of symmetry-equivalent atoms. The model expands class scores back to atoms and projects onto the complete GraftJoint order. The run checks ranks and ties for every test molecule and all nine CYPs. The output contains both GraftJoint and IsoPanel for a paired comparison.

## ScaleHalf for withheld enzymes

    fit-env/bin/python protein.py
    fit-env/bin/python evaluate.py one
    fit-env/bin/python evaluate.py pair

The first command verifies UniProt sequence checksums and uses frozen ESM-2. For archived sequences use the --fasta option with nine UniProt FASTA entries and the standard sp|accession| headers. The reference positions are mapped from CYP2C9. Native pocket indices refer to the corresponding UniProt sequence. No target site labels are used to obtain protein features.

[scalehalf.py](scalehalf.py) removes all records of the target CYPs before fitting the atomic standardizer, pair weights, residue basis and pocket model. The transfer folds additionally exclude training substrates with test-set Morgan similarity of 0.40 or greater. A single holdout uses a shared forest to constrain ranks. The dual holdout uses unprojected interactions. The predictor returns class scores, individual residue terms and the pocket contribution. Their sum is checked at inference. The pair loop considers each of the 36 unordered pairs.

For a small run or a sensitivity analysis use, for example,

    fit-env/bin/python evaluate.py pair --fold public4 --held 1A2 2D6
    fit-env/bin/python evaluate.py pair --drop-3a4
    fit-env/bin/python evaluate.py pair --balance

The last option redistributes training weight among non-CYP3A4 pairs. Both modes accept --drop-3a4. Compare deletion effects on the same non-CYP3A4 test pairs. A single fold can have no eligible cases for a given pair.

## Residue and pocket fusion

Run these models after preparing the public folds, atom features and protein representations above. The pair mode fits each model after excluding both target enzymes. ScaleHalf remains the default.

    fit-env/bin/python evaluate.py pair --fold public4 --held 1A2 2D6 --fusion adaptive
    fit-env/bin/python evaluate.py pair --fold public4 --held 1A2 2D6 --fusion joint
    fit-env/bin/python evaluate.py pair --fold public4 --held 1A2 2D6 --fusion balanced --inputs residue
    fit-env/bin/python evaluate.py pair --fold public4 --held 1A2 2D6 --fusion independent

Omit both `--fold` and `--held` to run all pairs in all five folds. [score_fusion.py](score_fusion.py) implements four alternatives.

- `adaptive` uses the positive part of the cosine between centred residue and pocket score differences over all atom classes. The pocket weight is q/(1 + q), where q is this nonnegative agreement. A constant profile gives the residue branch full weight.
- `joint` fits the concatenated residue and pocket features using the loss on complete inputs.
- `balanced` assigns equal weight to the complete, residue-only and pocket-only losses.
- `independent` assigns equal weight to the two single-source losses.

For the three bilinear models, `--inputs` selects `both` (default), `residue` or `pocket` at prediction time. The coefficients stay fixed when a source is omitted. The existing `--balance` flag changes the training weights of enzyme pairs in ScaleHalf. It is separate from `--fusion balanced`, which weights input patterns.

## Reading the outputs

Each command writes a local CSV to results/. Rows identify the split, hashed substrate and scaffold, method, held enzyme set, annotation tier, number of comparisons, accuracy and logistic loss. No records are uploaded. Within each substrate, the scorer averages over exclusive site pairs and then over eligible enzyme pairs. Ties receive half credit. Known and dual holdouts give equal weight to substrates, single holdouts give equal weight to target enzymes. In a single holdout accuracy uses projected scores and loss uses the raw margin. The all tier takes the union before computing exclusivity, so some primary comparisons disappear.

Regenerating conformers or using other numerical libraries can change individual outputs. These commands cover the public nine-CYP models. They do not reconstruct the separately curated historical cohorts or external benchmark services.

## Steroid templates and sequence residuals

The optional [steroid module](steroid.py) scores alternative sites on one substrate. It is separate from the nine-CYP training loop. It accepts your atom classes, per-enzyme sequence scores and the local structures described in [data sources](../DATA_SOURCES.md#structural-templates). No docking or model fitting takes place in this module.

Run the offline checks from this directory in the fitting environment.

    fit-env/bin/python -m unittest -v test_cyp test_steroid

The example below takes an RDKit heavy-atom molecule in feature order, consecutive zero-based atom-class IDs and an ordered list of enzymes. Each column corresponds to one atom class. The one-dimensional shared vector is the centred log class mass per atom, with 0.001 added to the mass before taking the log. The centred sequence matrix contains the mean of the scale-matched local and pocket estimates. The scale is the root mean square of the training CYP interaction scores after centring over training CYPs at each atom class. Supply this scale and the fitted scores from the same substrate and fold.

~~~python
from pathlib import Path
import steroid

def paired_scores(mol, classes, enzymes, shared, sequence, scale, pdb_dir):
    profiles = {p: steroid.distances(Path(pdb_dir) / (p + ".pdb"), p)
                for p in steroid.LIGAND}
    g = steroid.geometry(mol, classes, enzymes, profiles, scale)
    scores, residual = steroid.fuse(shared, g, sequence)
    return scores, residual
~~~

For candidate classes i and j and enzyme rows 0 and 1 the margin is
(S[0,i] − S[0,j]) − (S[1,i] − S[1,j]). A positive margin assigns i to row 0 and j to row 1. Exchanging the enzymes or sites reverses its sign. The shared vector cancels. The residual removes the component of each sequence row parallel to its geometry row. A squared geometry norm at or below 1e−12 leaves the sequence row unchanged. A missing template, an unmappable skeleton or a constant distance-derived score gives zero geometry. The expanded template set includes the CYP11B1 proxy. The earlier score uses the original templates plus the full sequence term without projection.

The historical analysis used its own frozen external sequence fits and exclusions. These routines reproduce the structural scoring step given those inputs. They do not infer the original site labels or recover the historical fits.
