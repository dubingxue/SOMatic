"""Construct a public-only scaffold split using the first of five folds."""
from split import split_data
from pathlib import Path
import json

if __name__ == "__main__":
    if not Path("cache/public.json").is_file():
        raise RuntimeError("Run prepare.py first")
    split_data(public_only=True)
