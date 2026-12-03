
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuromesa import CLASSES
from neuromesa.evaluation import confusion_table, diagnostic_metrics, restrict_to_classes
from neuromesa.models import build_model
from neuromesa.training import make_loader, n_features, predict
from neuromesa.utils import ensure_dir, get_device, load_json, save_json
from neuromesa.visuals import plot_metric_bars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="outputs/final_model")
    ap.add_argument("--external", default="data/manifests/external_OASIS3.csv")
    ap.add_argument("--internal-summary", default="outputs/runs/main/diagnosis_summary.json")
    args = ap.parse_args()
    md = Path(args.model_dir)
    meta = load_json(md / "final_model.json")
    cfg, fs = meta["config"], meta["feature_sets"]
    with open(md / "preprocessor.pkl", "rb") as fh:
        prep = pickle.load(fh)
    device = get_device(cfg["device"])
    model = build_model(cfg, n_features(fs))
    model.load_state_dict(torch.load(md / "neuromesa_net_final.pt", map_location="cpu"))
    ext = pd.read_csv(args.external)
    name = Path(args.external).stem.replace("external_", "")
    preds = predict(model, make_loader(prep.transform(ext), cfg, fs, False), device)
    present = sorted({CLASSES.index(c) for c in ext.diagnosis.unique()})
    proba = restrict_to_classes(preds["proba"], present)
    metrics = diagnostic_metrics(preds["label"], proba, present)
    out = ensure_dir(Path(cfg["output_dir"]) / "external" / name)
    confusion_table(preds["label"], proba, present).to_csv(out / "confusion_matrix.csv")
    np.savez_compressed(out / "predictions.npz", **preds)
    save_json({"cohort": name, "classes_present": [CLASSES[c] for c in present], **metrics}, out / "metrics.json")
    bars = {f"{name} (external)": metrics}
    if Path(args.internal_summary).exists():
        bars = {"ADNI + PPMI (internal)": load_json(args.internal_summary)["fold_mean"], **bars}
    plot_metric_bars({k: {m: v[m] for m in ["accuracy", "precision", "recall", "f1"]} for k, v in bars.items()},
                     ["accuracy", "precision", "recall", "f1"], out / "internal_vs_external.png", "Performance (%)")
    print(metrics)


if __name__ == "__main__":
    main()
