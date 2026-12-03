
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neuromesa.evaluation import (bootstrap_accuracy_difference, corrected_resampled_ttest, delong_macro_auc_test,
                                  holm_adjust)
from neuromesa.models import BASELINES
from neuromesa.reporting import load_fold_predictions, pooled
from neuromesa.utils import load_config


def fold_acc(results):
    return np.array([100 * (r["preds"]["proba"].argmax(1) == r["preds"]["label"]).mean() for r in results])


def aligned(P, ids):
    order = {s: i for i, s in enumerate(P["subject_id"])}
    idx = np.array([order[s] for s in ids])
    return {k: v[idx] for k, v in P.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    runs = Path(cfg["output_dir"]) / "runs"
    main_res = load_fold_predictions(runs / "main")
    PM = pooled(main_res)
    n_test = np.mean([len(r["preds"]["label"]) for r in main_res])
    n_train = len(PM["label"]) - n_test
    rows = []
    for name in BASELINES:
        d = runs / f"baseline_{name}"
        if not d.exists():
            continue
        res = load_fold_predictions(d)
        PB = aligned(pooled(res), PM["subject_id"])
        _, p_t = corrected_resampled_ttest(fold_acc(main_res), fold_acc(res), n_train, n_test)
        diff, lo, hi = bootstrap_accuracy_difference(PM["label"], PM["proba"].argmax(1), PB["proba"].argmax(1),
                                                     cfg["evaluation"]["bootstrap_resamples"], seed=cfg["seed"])
        classes = sorted(np.unique(PM["label"]).tolist())
        _, p_d = delong_macro_auc_test(PM["label"], PM["proba"], PB["proba"], classes)
        rows.append({"comparison": f"NeuroMESA-Net vs {name}", "accuracy_difference": diff, "ci_low": lo, "ci_high": hi,
                     "p_ttest": p_t, "p_delong": p_d})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_ttest_holm"] = holm_adjust(df.p_ttest.tolist())
        df["p_delong_holm"] = holm_adjust(df.p_delong.tolist())
        a = cfg["evaluation"]["alpha"]
        df["significant"] = [("Accuracy" if t < a else "") + (" and AUC" if (d < a and t < a) else ("AUC" if d < a else ""))
                             or "None" for t, d in zip(df.p_ttest_holm, df.p_delong_holm)]
    df.to_csv(Path(cfg["output_dir"]) / "significance.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
