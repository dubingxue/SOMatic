"""Launch the public scaffold benchmark from the code directory."""
import subprocess, sys, os, hashlib, json, argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument(
    "--weights", required=True, help="local Uni-Mol2 folder containing modelzoo/84M/checkpoint.pt"
)
parser.add_argument("--encoder", default=sys.executable, help="interpreter with unimol_tools")
args = parser.parse_args()
for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[k] = "1"
for d in ("cache", "results", "performance/reports", "performance/intermediate"):
    Path(d).mkdir(parents=True, exist_ok=True)
if not Path("cache/public.zip").is_file():
    import urllib.request

    urllib.request.urlretrieve(
        "https://codeload.github.com/dmis-lab/ATTNSOM/zip/0faa38bbd1665262efb3642a2a3ae0f83c928a49",
        "cache/public.zip",
    )


def launch(*cmd):
    subprocess.run(list(cmd), check=True)


P = sys.executable
panels = ["public_scaffold", "public1", "public2", "public3", "public4"]

launch(P, "prepare.py")
assert json.load(open("source_hashes.json")) == json.load(open("results/source_hashes.json"))
launch(P, "public_split.py")
launch(P, "outer_folds.py")
launch(args.encoder, "encode_public.py", args.weights)
launch(P, "check_encoder.py")
launch(P, "verify_inputs.py", panels[0])
launch(P, "baseline.py", panels[0])
launch(P, "base_extra.py", *panels[1:])
for arm in ["forest", "net"]:
    launch(P, "train_local.py", arm, *panels)
launch(P, "tune_rank.py", *panels)
launch(P, "fit_all.py")
for model in ("cyp_train", "cyp_combo", "cyp_exact", "joint_cyp"):
    launch(P, model + ".py")
for arm in ["ordinary", "joint"]:
    launch(P, "joint_net.py", arm)
for script in ["guard_model", "guard_graph", "guard_cache"]:
    launch(P, script + ".py")
