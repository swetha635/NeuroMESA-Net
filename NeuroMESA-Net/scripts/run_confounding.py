
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neuromesa import CLASSES
from neuromesa.data import make_subject_folds
from neuromesa.evaluation import diagnostic_metrics, linear_probe, restrict_to_classes
from neuromesa.experiments import config_with, cross_validate, load_development
from neuromesa.reporting import load_fold_predictions, pooled
from neuromesa.training import run_fold
from neuromesa.utils import get_device, get_logger, load_config, save_json

CI = {c: i for i, c in enumerate(CLASSES)}


def probe_rows(run_dir: Path, table: pd.DataFrame, label: str) -> list[dict]:
    P = pooled(load_fold_predictions(run_dir))
    meta = table.set_index("subject_id").loc[P["subject_id"]]
    cn = (meta["diagnosis"] == "CN").to_numpy()
    rows = []
    res = linear_probe(P["embedding"][cn], meta["cohort"].to_numpy()[cn])
    rows.append({"analysis": "cohort probe", "setting": label, **res})
    man = meta["scanner_manufacturer"].to_numpy()[cn]
    keep = np.isin(man, ["Siemens", "GE", "Philips"])
    if keep.sum() > 10:
        res = linear_probe(P["embedding"][cn][keep], man[keep])
        rows.append({"analysis": "scanner probe", "setting": label, **res})
    return rows


def single_split(train_table, test_table, cfg, seed):
    """fold 0: train/val from train_table (10% val, stratified), test = test_table."""
    f = make_subject_folds(train_table, 5, cfg["data"]["validation_fraction"], seed)
    f0 = f[f.fold == 0].copy()
    f0.loc[f0.role == "test", "role"] = "train"
    f0 = pd.concat([f0, pd.DataFrame({"subject_id": test_table.subject_id, "fold": 0, "role": "test"})])
    return pd.concat([train_table, test_table], ignore_index=True), f0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--main-run", default=None, help="outputs/runs/main by default")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    device = get_device(cfg["device"])
    logger = get_logger("neuromesa.confounding", out_dir / "logs" / "confounding.log")
    table, folds = load_development(cfg)
    rows = probe_rows(Path(args.main_run or out_dir / "runs" / "main"), table, "with ComBat")

    no_combat = config_with(cfg, features={"use_combat": False})
    cross_validate(no_combat, "no_combat", table=table, folds=folds, progression=False)
    rows += probe_rows(out_dir / "runs" / "no_combat", table, "trained without ComBat")

    within = {"PD vs CN (PPMI)": ("PPMI", ["CN", "PD"]), "AD vs CN (ADNI)": ("ADNI", ["CN", "AD"]),
              "MCI vs CN (ADNI)": ("ADNI", ["CN", "MCI"])}
    for name, (coh, cls) in within.items():
        sub = table[(table.cohort == coh) & table.diagnosis.isin(cls)].reset_index(drop=True)
        sub_folds = make_subject_folds(sub, cfg["data"]["n_folds"], cfg["data"]["validation_fraction"], cfg["seed"])
        res = cross_validate(cfg, f"within_{coh}_{'_'.join(cls)}", table=sub, folds=sub_folds, progression=False)
        P = pooled(res["results"])
        present = [CI[c] for c in cls]
        m = diagnostic_metrics(P["label"], restrict_to_classes(P["proba"], present), present)
        rows.append({"analysis": "within-cohort", "setting": name, "accuracy": m["accuracy"], "roc_auc": m["roc_auc"]})

    # cohort-swap: PD vs CN with CN taken only from ADNI; tested on PPMI controls
    train_t = table[((table.cohort == "ADNI") & (table.diagnosis == "CN")) | ((table.cohort == "PPMI") & (table.diagnosis == "PD"))]
    test_t = table[(table.cohort == "PPMI") & (table.diagnosis == "CN")]
    tt, ff = single_split(train_t.reset_index(drop=True), test_t.reset_index(drop=True), cfg, cfg["seed"])
    r = run_fold(tt, ff, 0, cfg, device, logger=logger, out_dir=out_dir / "runs" / "cohort_swap")
    pr = restrict_to_classes(r["preds"]["proba"], [CI["CN"], CI["PD"]]).argmax(1)
    spec = (pr == CI["CN"]).mean()
    rows.append({"analysis": "cohort-swap", "setting": "specificity on PPMI CN", "specificity": 100 * spec,
                 "correct": int((pr == CI["CN"]).sum()), "n": int(len(pr))})

    # leave-one-cohort-out: train on ADNI only, test on OASIS-3
    ext_path = Path(cfg["data"]["manifest_dir"]) / "external_OASIS3.csv"
    if ext_path.exists():
        oasis = pd.read_csv(ext_path)
        adni = table[table.cohort == "ADNI"].reset_index(drop=True)
        tt, ff = single_split(adni, oasis, cfg, cfg["seed"])
        r = run_fold(tt, ff, 0, cfg, device, logger=logger, out_dir=out_dir / "runs" / "leave_one_cohort_out")
        present = [CI["CN"], CI["MCI"], CI["AD"]]
        m = diagnostic_metrics(r["preds"]["label"], restrict_to_classes(r["preds"]["proba"], present), present)
        rows.append({"analysis": "leave-one-cohort-out", "setting": "train ADNI, test OASIS-3",
                     "accuracy": m["accuracy"], "roc_auc": m["roc_auc"]})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "confounding_summary.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
