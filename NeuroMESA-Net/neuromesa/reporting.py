
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from neuromesa import CLASSES
from neuromesa.evaluation import (consistency_check, diagnostic_metrics, evaluate_endpoint, per_class_metrics,
                                  mean_predicted_cumulative_hazard, nelson_aalen)
from neuromesa.evaluation.survival import prepare_fold_endpoint
from neuromesa.utils import ensure_dir, save_json

ALL = list(range(len(CLASSES)))


def load_fold_predictions(run_dir: str | Path, reverters: bool = False) -> list[dict]:
    suffix = "_reverters" if reverters else ""
    out = []
    for d in sorted(Path(run_dir).glob("fold_*")):
        test = dict(np.load(d / f"test_predictions{suffix}.npz", allow_pickle=True))
        train = dict(np.load(d / f"train_predictions{suffix}.npz", allow_pickle=True))
        out.append({"fold": int(d.name.split("_")[1]), "preds": test, "train_preds": train})
    return out


def pooled(results: list[dict], key="preds") -> dict:
    keys = results[0][key].keys()
    return {k: np.concatenate([r[key][k] for r in results]) for k in keys}


def diagnostic_report(results: list[dict], table: pd.DataFrame, out_dir: str | Path) -> dict:
    out_dir = ensure_dir(out_dir)
    folds = []
    for r in results:
        p = r["preds"]
        m = diagnostic_metrics(p["label"], p["proba"], ALL)
        m["fold"] = r["fold"]
        folds.append(m)
    fdf = pd.DataFrame(folds).set_index("fold")
    summary = pd.concat([fdf, fdf.mean().to_frame("mean").T, fdf.std(ddof=1).to_frame("sd").T])
    summary.to_csv(out_dir / "diagnosis_per_fold.csv")

    P = pooled(results)
    per_class = per_class_metrics(P["label"], P["proba"], ALL)
    per_class.to_csv(out_dir / "diagnosis_per_class_pooled.csv", index=False)
    check = consistency_check(P["label"], P["proba"])

    cohort_of = table.set_index("subject_id")["cohort"]
    rows = []
    for coh in ["ADNI", "PPMI"]:
        sel = np.array([cohort_of.get(s) == coh for s in P["subject_id"]])
        if sel.any():
            present = sorted(np.unique(P["label"][sel]).tolist())
            m = diagnostic_metrics(P["label"][sel], P["proba"][sel], present)
            m["cohort"] = coh
            rows.append(m)
    pd.DataFrame(rows).to_csv(out_dir / "diagnosis_per_cohort.csv", index=False)
    report = {"fold_mean": fdf.mean().to_dict(), "fold_sd": fdf.std(ddof=1).to_dict(), "consistency": check}
    save_json(report, out_dir / "diagnosis_summary.json")
    return report


def progression_report(results: list[dict], endpoints: list[str], out_dir: str | Path, tau=36.0, tau2=24.0,
                       ibs_range=(6.0, 36.0), n_boot=1000) -> dict:
    """Per fold, Breslow H0 and the censoring distribution are fitted on the training predictions and
    applied to the test fold; the test-fold quantities are then pooled for every metric."""
    out_dir = ensure_dir(out_dir)
    report, curves = {}, {}
    grid = np.linspace(0, 96, 97)
    ibs_grid = np.linspace(ibs_range[0], ibs_range[1], 31)
    for k, ep in enumerate(endpoints):
        parts, pred_ch = [], []
        for r in results:
            tr, te = r["train_preds"], r["preds"]
            mtr, mte = tr["at_risk"][:, k] > 0.5, te["at_risk"][:, k] > 0.5
            if mte.sum() == 0 or tr["event"][mtr, k].sum() == 0:
                continue
            part = prepare_fold_endpoint(
                {"time": tr["time"][mtr, k], "event": tr["event"][mtr, k], "risk": tr["risk"][mtr, k]},
                {"time": te["time"][mte, k], "event": te["event"][mte, k], "risk": te["risk"][mte, k]},
                tau, tau2, ibs_grid)
            pred_ch.append(mean_predicted_cumulative_hazard(part["H0"], part["risk"], grid) * mte.sum())
            parts.append(part)
        if not parts:
            continue
        report[ep] = evaluate_endpoint(parts, tau, tau2, n_boot)
        T = np.concatenate([p["time"] for p in parts]); E = np.concatenate([p["event"] for p in parts])
        curves[ep] = {"grid": grid, "predicted": np.sum(pred_ch, 0) / len(T), "observed": nelson_aalen(T, E, grid)}
    save_json(report, out_dir / "progression_summary.json")
    np.savez_compressed(out_dir / "progression_curves.npz",
                        **{f"{ep}_{key}": v for ep, c in curves.items() for key, v in c.items()})
    return {"metrics": report, "curves": curves}
