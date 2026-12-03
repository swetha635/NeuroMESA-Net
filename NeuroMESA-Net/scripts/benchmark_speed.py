
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from neuromesa.models import build_baseline, build_model
from neuromesa.training import feature_sets, n_features
from neuromesa.utils import get_device, load_config


def dummy_batch(cfg, nf, device):
    D, H, W = cfg["data"]["image_shape"]
    return {"mri": torch.randn(1, 1, D, H, W, device=device), "pet": torch.randn(1, 1, D, H, W, device=device),
            "clinical": torch.randn(1, nf["clinical"], device=device), "biomarker": torch.randn(1, nf["biomarker"], device=device),
            "cognitive": torch.randn(1, nf["cognitive"], device=device), "availability": torch.ones(1, 5, device=device)}


@torch.no_grad()
def measure(model, batch, device, warmup=10, runs=100):
    model.eval().to(device)
    with FlopCounterMode(display=False) as fc:
        model(batch)
    flops = fc.get_total_flops() / 2  # multiply-accumulate counted once
    for _ in range(warmup):
        model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / runs * 1000
    params = sum(p.numel() for p in model.parameters()) / 1e6
    return {"parameters_M": params, "GFLOPs": flops / 1e9, "inference_ms": ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="*", default=["CNN", "ViT", "Transformer", "NeuroMESA-Net"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    nf = n_features(feature_sets(cfg))
    batch = dummy_batch(cfg, nf, device)
    rows = []
    for name in args.models:
        m = build_model(cfg, nf) if name == "NeuroMESA-Net" else build_baseline(name, nf)
        rows.append({"model": name, **measure(m, batch, device)})
    df = pd.DataFrame(rows)
    df.to_csv(Path(cfg["output_dir"]) / "computational_cost.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
