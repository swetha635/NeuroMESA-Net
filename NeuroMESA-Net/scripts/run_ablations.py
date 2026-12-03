
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from neuromesa.experiments import cross_validate, load_development
from neuromesa.utils import load_config


def variants(cfg):
    ldi = cfg["features"]["label_defining"]
    return {
        "without_hybrid_attention": {"model_overrides": {"use_hybrid_attention": False}},
        "without_transformer": {"model_overrides": {"use_transformer": False}},
        "without_cross_modal": {"model_overrides": {"use_cross_modal": False}},
        "without_pet_spect": {"removed_modalities": ["pet"]},
        "without_clinical": {"removed_modalities": ["clinical"]},
        "without_mri": {"removed_modalities": ["mri"]},
        "without_cognitive": {"removed_modalities": ["cognitive"]},
        "without_label_defining": {"drop_features": ldi},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    table, folds = load_development(cfg)
    rows = []
    for name, kw in variants(cfg).items():
        if args.only and name not in args.only:
            continue
        out = cross_validate(cfg, f"ablation_{name}", table=table, folds=folds, progression=(name == "without_label_defining"), **kw)
        m, s = out["diagnosis"]["fold_mean"], out["diagnosis"]["fold_sd"]
        rows.append({"configuration": name, "accuracy": m["accuracy"], "accuracy_sd": s["accuracy"],
                     "f1": m["f1"], "f1_sd": s["f1"], "roc_auc": m["roc_auc"], "roc_auc_sd": s["roc_auc"]})
    df = pd.DataFrame(rows)
    df.to_csv(Path(cfg["output_dir"]) / "ablation_summary.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
