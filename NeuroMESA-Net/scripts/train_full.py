
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from neuromesa.experiments import load_development
from neuromesa.training import apply_grid_point, run_fold
from neuromesa.utils import ensure_dir, get_device, get_logger, load_config, load_json, save_json, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--cv-run", default=None, help="run directory whose most frequent grid point is reused")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_dir = ensure_dir(Path(cfg["output_dir"]) / "final_model")
    logger = get_logger("neuromesa.final", out_dir / "train.log")
    cv_dir = Path(args.cv_run or Path(cfg["output_dir"]) / "runs" / "main")
    points = [load_json(p)["grid_point"] for p in sorted(cv_dir.glob("fold_*/fold_summary.json"))]
    points = [p for p in points if p]
    if points:
        from collections import Counter
        best = dict(Counter(tuple(sorted(p.items())) for p in points).most_common(1)[0][0])
        cfg = apply_grid_point(cfg, best)
        logger.info(f"selected configuration: {best}")
    table, _ = load_development(cfg)
    strata = table["cohort"].astype(str) + "_" + table["diagnosis"].astype(str)
    tr_ids, va_ids = train_test_split(table.subject_id, test_size=cfg["data"]["validation_fraction"],
                                      random_state=cfg["seed"], stratify=strata)
    # role "test" re-uses the validation participants only so that run_fold can return predictions;
    # no test metric of the final model is reported on development data
    f0 = pd.concat([pd.DataFrame({"subject_id": tr_ids, "role": "train"}),
                    pd.DataFrame({"subject_id": va_ids, "role": "val"}),
                    pd.DataFrame({"subject_id": va_ids, "role": "test"})]).assign(fold=0)
    r = run_fold(table, f0, 0, cfg, get_device(cfg["device"]), grid_search=False, logger=logger, out_dir=out_dir)
    import torch
    torch.save(r["model"].state_dict(), out_dir / "neuromesa_net_final.pt")
    with open(out_dir / "preprocessor.pkl", "wb") as fh:
        pickle.dump(r["preprocessor"], fh)
    save_json({"feature_sets": r["feature_sets"], "config": cfg, "history": r["history"]}, out_dir / "final_model.json")
    logger.info(f"final model saved to {out_dir}")


if __name__ == "__main__":
    main()
