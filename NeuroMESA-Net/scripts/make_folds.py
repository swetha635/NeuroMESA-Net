
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from neuromesa.data import make_subject_folds, save_folds
from neuromesa.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="data/manifests/folds.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dev = pd.read_csv(Path(cfg["data"]["manifest_dir"]) / "development.csv")
    folds = make_subject_folds(dev, cfg["data"]["n_folds"], cfg["data"]["validation_fraction"], cfg["seed"])
    save_folds(folds, args.out)
    counts = folds.merge(dev[["subject_id", "cohort", "diagnosis"]], on="subject_id")
    print(counts[counts.role == "test"].groupby(["fold", "cohort", "diagnosis"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
