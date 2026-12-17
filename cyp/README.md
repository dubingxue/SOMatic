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

## Reading the outputs

Each command writes a local CSV to results/. Rows identify the split, hashed substrate and scaffold, method, held enzyme set, annotation tier, number of comparisons, accuracy and logistic loss. No records are uploaded. Within each substrate, the scorer averages over exclusive site pairs and then over eligible enzyme pairs. Ties receive half credit. Known and dual holdouts give equal weight to substrates, single holdouts give equal weight to target enzymes. In a single holdout accuracy uses projected scores and loss uses the raw margin. The all tier takes the union before computing exclusivity, so some primary comparisons disappear.

Regenerating conformers or using other numerical libraries can change individual outputs. These commands cover the public nine-CYP models. They do not reconstruct the separately curated historical cohorts or external benchmark services.
