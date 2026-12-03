
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd

from neuromesa.data import load_folds
from neuromesa.reporting import diagnostic_report, load_fold_predictions, progression_report
from neuromesa.training import run_cross_validation
from neuromesa.utils import ensure_dir, get_device, get_logger, load_config, save_json, set_seed


def load_development(cfg: dict, folds_path: str | None = None):
    mdir = Path(cfg["data"]["manifest_dir"])
    table = pd.read_csv(mdir / "development.csv")
    folds = load_folds(folds_path or mdir / "folds.csv")
    return table, folds


def cross_validate(cfg: dict, tag: str, model_name: str = "NeuroMESA-Net", drop_features=(), removed_modalities=(),
                   model_overrides: dict | None = None, grid_search: bool = True, table=None, folds=None,
                   progression: bool = True) -> dict:
    set_seed(cfg["seed"])
    out_dir = ensure_dir(Path(cfg["output_dir"]) / "runs" / tag)
    logger = get_logger(f"neuromesa.{tag}", out_dir / "train.log")
    device = get_device(cfg.get("device", "cuda"))
    if table is None or folds is None:
        table, folds = load_development(cfg)
    save_json({"tag": tag, "model": model_name, "drop_features": list(drop_features),
               "removed_modalities": list(removed_modalities), "model_overrides": model_overrides or {},
               "grid_search": grid_search, "config": cfg}, out_dir / "run_settings.json")
    results = run_cross_validation(table, folds, cfg, device, model_name=model_name, drop_features=drop_features,
                                   removed_modalities=removed_modalities, model_overrides=model_overrides,
                                   grid_search=grid_search, logger=logger, out_dir=out_dir)
    diag = diagnostic_report(results, table, out_dir)
    out = {"diagnosis": diag, "results": results, "out_dir": out_dir}
    if progression and model_name == "NeuroMESA-Net":
        pc = cfg["progression"]
        n_boot = cfg["evaluation"]["bootstrap_resamples"]
        out["progression"] = progression_report(results, pc["endpoints"], out_dir, pc["horizon_months"],
                                                pc["secondary_horizon_months"], tuple(pc["ibs_range_months"]), n_boot)
        rev = load_fold_predictions(out_dir, reverters=True)
        out["progression_reverters"] = progression_report(rev, pc["endpoints"], out_dir / "with_reverters",
                                                          pc["horizon_months"], pc["secondary_horizon_months"],
                                                          tuple(pc["ibs_range_months"]), n_boot)
    logger.info(f"{tag}: accuracy {diag['fold_mean']['accuracy']:.2f} +/- {diag['fold_sd']['accuracy']:.2f}")
    return out


def config_with(cfg: dict, **sections) -> dict:
    c = copy.deepcopy(cfg)
    for sec, vals in sections.items():
        c[sec].update(vals)
    return c


__all__ = ["load_config", "cross_validate", "load_development", "config_with"]
