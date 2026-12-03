
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from neuromesa.data import (CNAnchoredComBat, MultimodalCohortDataset, TabularScaler, collate,
                            event_stratified_sampler_weights, ids_for)
from neuromesa.models import build_baseline, build_model
from neuromesa.utils import ensure_dir, save_json, set_seed

from .trainer import fit, predict


def feature_sets(cfg: dict, drop: list[str] | tuple = ()) -> dict:
    f = cfg["features"]
    return {m: [c for c in f[m] if c not in drop] for m in ("clinical", "biomarker", "cognitive")}


def n_features(fs: dict) -> dict:
    return {m: max(len(v), 1) for m, v in fs.items()}


class FoldPreprocessor:
    
    def __init__(self, cfg: dict, fs: dict):
        self.cfg, self.fs = cfg, fs
        use = cfg["features"].get("use_combat", True)
        harm = [c for c in cfg["features"]["harmonise"] if use and any(c in v for v in fs.values())]
        self.combat = CNAnchoredComBat(harm, cfg["features"]["harmonise_batch"], cfg["features"]["harmonise_covariates"]) if harm else None
        self.scaler = TabularScaler(sorted({c for v in fs.values() for c in v}))

    def fit(self, train: pd.DataFrame) -> "FoldPreprocessor":
        t = train
        if self.combat is not None:
            try:
                t = self.combat.fit_transform(train)
            except (np.linalg.LinAlgError, ValueError):
                self.combat = None
        self.scaler.fit(t)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        t = self.combat.transform(df) if self.combat is not None else df
        return self.scaler.transform(t)


def make_loader(df, cfg, fs, train=False, removed=(), include_reverters=False, batch_size=None, volume_loader=None):
    ds = MultimodalCohortDataset(df, fs, cfg["progression"]["endpoints"], cfg["data"]["image_shape"], train=train,
                                 modality_dropout=cfg["training"]["modality_dropout"], removed_modalities=removed,
                                 include_reverters=include_reverters, volume_loader=volume_loader, seed=cfg["seed"])
    bs = batch_size or cfg["training"]["batch_size"]
    if train:
        w = event_stratified_sampler_weights(df.reset_index(drop=True), cfg["progression"]["endpoints"])
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(df), replacement=True)
        return DataLoader(ds, bs, sampler=sampler, collate_fn=collate, num_workers=cfg["data"]["num_workers"], drop_last=len(df) > bs)
    return DataLoader(ds, bs, shuffle=False, collate_fn=collate, num_workers=cfg["data"]["num_workers"])


def build_any(model_name: str, cfg: dict, fs: dict, **overrides):
    if model_name == "NeuroMESA-Net":
        return build_model(cfg, n_features(fs), **overrides)
    return build_baseline(model_name, n_features(fs), len(cfg["data"]["classes"]))


def grid_configurations(cfg: dict) -> list[dict]:
    g = cfg["grid_search"]
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[g[k] for k in keys])]


def apply_grid_point(cfg: dict, point: dict) -> dict:
    import copy
    c = copy.deepcopy(cfg)
    c["training"]["learning_rate"] = point["learning_rate"]
    c["training"]["batch_size"] = point["batch_size"]
    c["model"]["transformer_layers"] = point["transformer_layers"]
    c["model"]["embed_dim"] = point["embed_dim"]
    return c


def run_fold(table: pd.DataFrame, folds: pd.DataFrame, fold: int, cfg: dict, device, model_name="NeuroMESA-Net",
             drop_features=(), removed_modalities=(), model_overrides=None, grid_search=True, logger=None,
             volume_loader=None, out_dir: str | Path | None = None) -> dict:
  
    fs = feature_sets(cfg, drop_features)
    tr = table[table.subject_id.isin(ids_for(folds, fold, "train"))]
    va = table[table.subject_id.isin(ids_for(folds, fold, "val"))]
    te = table[table.subject_id.isin(ids_for(folds, fold, "test"))]
    prep = FoldPreprocessor(cfg, fs).fit(tr)
    tr_s, va_s, te_s = prep.transform(tr), prep.transform(va), prep.transform(te)

    points = grid_configurations(cfg) if grid_search else [None]
    best = {"val_loss": float("inf")}
    for point in points:
        c = apply_grid_point(cfg, point) if point else cfg
        set_seed(cfg["seed"] + fold)
        model = build_any(model_name, c, fs, **(model_overrides or {}))
        tl = make_loader(tr_s, c, fs, True, removed_modalities, volume_loader=volume_loader)
        vl = make_loader(va_s, c, fs, False, removed_modalities, volume_loader=volume_loader)
        model, hist = fit(model, tl, vl, c, device, logger)
        vloss = min(hist.val_loss)
        if logger:
            logger.info(f"fold {fold} | {model_name} | grid {point} | best val loss {vloss:.4f}")
        if vloss < best["val_loss"]:
            best = {"val_loss": vloss, "model": model, "history": hist, "point": point, "cfg": c}
    test_loader = make_loader(te_s, best["cfg"], fs, False, removed_modalities, volume_loader=volume_loader)
    preds = predict(best["model"], test_loader, device)
    train_preds = predict(best["model"], make_loader(tr_s, best["cfg"], fs, False, removed_modalities,
                                                     volume_loader=volume_loader), device)
    # sensitivity analysis: same model, progression targets with diagnostic reverters included
    rev_preds = predict(best["model"], make_loader(te_s, best["cfg"], fs, False, removed_modalities, True,
                                                   volume_loader=volume_loader), device)
    rev_train = predict(best["model"], make_loader(tr_s, best["cfg"], fs, False, removed_modalities, True,
                                                   volume_loader=volume_loader), device)
    result = {"fold": fold, "preds": preds, "train_preds": train_preds, "preds_reverters": rev_preds,
              "train_preds_reverters": rev_train, "history": best["history"].as_dict(),
              "grid_point": best["point"], "model": best["model"], "preprocessor": prep, "feature_sets": fs}
    if out_dir:
        d = ensure_dir(Path(out_dir) / f"fold_{fold}")
        torch.save(best["model"].state_dict(), d / "weights.pt")
        np.savez_compressed(d / "test_predictions.npz", **preds)
        np.savez_compressed(d / "train_predictions.npz", **train_preds)
        np.savez_compressed(d / "test_predictions_reverters.npz", **rev_preds)
        np.savez_compressed(d / "train_predictions_reverters.npz", **rev_train)
        save_json({"history": result["history"], "grid_point": best["point"], "scaler": prep.scaler.state_dict()},
                  d / "fold_summary.json")
    return result


def run_cross_validation(table, folds, cfg, device, **kw) -> list[dict]:
    return [run_fold(table, folds, f, cfg, device, **kw) for f in sorted(folds.fold.unique())]


def selected_configuration(results: list[dict]) -> dict | None:
    """The grid point chosen most often across folds (used to train the final model)."""
    pts = [tuple(sorted(r["grid_point"].items())) for r in results if r["grid_point"]]
    if not pts:
        return None
    from collections import Counter
    return dict(Counter(pts).most_common(1)[0][0])
