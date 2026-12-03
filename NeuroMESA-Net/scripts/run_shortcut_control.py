
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neuromesa.data import ids_for
from neuromesa.evaluation import tabular_shortcut_baselines
from neuromesa.experiments import cross_validate, load_development
from neuromesa.utils import load_config, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    table, folds = load_development(cfg)
    f = cfg["features"]
    sets = {"label_defining_only": f["label_defining"],
            "all_cognitive_clinical": sorted(set(f["cognitive"] + f["clinical"]))}
    rows = []
    for set_name, cols in sets.items():
        per_fold = {"logistic_regression": [], "gradient_boosting": []}
        for k in sorted(folds.fold.unique()):
            tr = table[table.subject_id.isin(ids_for(folds, k, "train") + ids_for(folds, k, "val"))]
            te = table[table.subject_id.isin(ids_for(folds, k, "test"))]
            res = tabular_shortcut_baselines(tr, te, cols, seed=cfg["seed"])
            for m in per_fold:
                per_fold[m].append({kk: v for kk, v in res[m].items() if kk != "proba"})
        for m, lst in per_fold.items():
            df = pd.DataFrame(lst)
            rows.append({"model": m, "inputs": set_name, **{f"{c}_mean": df[c].mean() for c in df},
                         **{f"{c}_sd": df[c].std(ddof=1) for c in df}})
    for tag, kw in {"imaging_biomarker_only": {"removed_modalities": ["clinical", "cognitive"]},
                    "without_label_defining": {"drop_features": f["label_defining"]}}.items():
        out = cross_validate(cfg, f"shortcut_{tag}", table=table, folds=folds, progression=(tag == "without_label_defining"), **kw)
        pc = pd.read_csv(out["out_dir"] / "diagnosis_per_class_pooled.csv")
        rows.append({"model": "NeuroMESA-Net", "inputs": tag,
                     "accuracy_mean": out["diagnosis"]["fold_mean"]["accuracy"], "accuracy_sd": out["diagnosis"]["fold_sd"]["accuracy"],
                     "macro_f1_mean": out["diagnosis"]["fold_mean"]["f1"], "macro_f1_sd": out["diagnosis"]["fold_sd"]["f1"],
                     "macro_auc_mean": out["diagnosis"]["fold_mean"]["roc_auc"], "macro_auc_sd": out["diagnosis"]["fold_sd"]["roc_auc"],
                     "mci_recall_mean": float(pc.loc[pc["class"] == "MCI", "recall"].iloc[0])})
    df = pd.DataFrame(rows)
    df.to_csv(Path(cfg["output_dir"]) / "shortcut_control.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
