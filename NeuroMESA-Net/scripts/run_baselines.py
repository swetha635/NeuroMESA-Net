
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from neuromesa.experiments import cross_validate, load_development
from neuromesa.models import BASELINES
from neuromesa.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="*", default=list(BASELINES))
    args = ap.parse_args()
    cfg = load_config(args.config)
    table, folds = load_development(cfg)
    rows = []
    for name in args.models:
        out = cross_validate(cfg, f"baseline_{name}", name, table=table, folds=folds, progression=False)
        rows.append({"model": name, **out["diagnosis"]["fold_mean"]})
    df = pd.DataFrame(rows)
    df.to_csv(Path(cfg["output_dir"]) / "baseline_comparison.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
