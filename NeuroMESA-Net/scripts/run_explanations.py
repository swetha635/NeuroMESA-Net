
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuromesa import CLASSES, MODALITIES
from neuromesa.data import ids_for
from neuromesa.explain import (GradCAM3D, attention_received, combined_explanation_score, deletion_curve,
                               embedding_similarity, gradcam_region_mass, kernel_shap_tabular, shap_modality_share,
                               shap_perturbation_drop, tabular_vector)
from neuromesa.experiments import load_development
from neuromesa.models import build_model
from neuromesa.training import FoldPreprocessor, feature_sets, make_loader, n_features
from neuromesa.utils import ensure_dir, get_device, load_config, load_json, save_json
from neuromesa.visuals import (plot_deletion_curves, plot_gradcam_slices, plot_modality_matrix, plot_shap_summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", default="outputs/runs/main")
    ap.add_argument("--shap-participants", type=int, default=50, help="explained participants per fold")
    ap.add_argument("--region-masks", default=None, help="dir with ad_regions.npy and pd_regions.npy (atlas masks, 128^3)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    table, folds = load_development(cfg)
    fs = feature_sets(cfg)
    names = [c for m in ("clinical", "biomarker", "cognitive") for c in fs[m]]
    sizes = {m: len(fs[m]) for m in fs}
    out = ensure_dir(Path(args.run) / "explanations")
    phis, Xs, sims, atts, del_rel, del_rnd, perturb, gc_mass = [], [], [], [], [], [], [], []
    for k in sorted(folds.fold.unique()):
        run_cfg = cfg
        summ = load_json(Path(args.run) / f"fold_{k}" / "fold_summary.json")
        if summ.get("grid_point"):
            from neuromesa.training import apply_grid_point
            run_cfg = apply_grid_point(cfg, summ["grid_point"])
        model = build_model(run_cfg, n_features(fs))
        model.load_state_dict(torch.load(Path(args.run) / f"fold_{k}" / "weights.pt", map_location="cpu"))
        model.to(device).eval()
        tr = table[table.subject_id.isin(ids_for(folds, k, "train"))]
        te = table[table.subject_id.isin(ids_for(folds, k, "test"))]
        prep = FoldPreprocessor(cfg, fs).fit(tr)
        tr_s, te_s = prep.transform(tr), prep.transform(te)
        te_loader = make_loader(te_s, run_cfg, fs, False, batch_size=8)
        sims.append(embedding_similarity(model, te_loader, device))
        atts.append(attention_received(model, te_loader, device))

        bg_loader = make_loader(tr_s.sample(min(cfg["explain"]["shap_background"], len(tr_s)), random_state=k),
                                run_cfg, fs, False, batch_size=len(tr_s))
        background = tabular_vector(next(iter(bg_loader)))
        medians = np.median(tabular_vector(next(iter(make_loader(tr_s, run_cfg, fs, False, batch_size=len(tr_s))))), 0)
        ex = te_s.sample(min(args.shap_participants, len(te_s)), random_state=k)
        batch = next(iter(make_loader(ex, run_cfg, fs, False, batch_size=len(ex))))
        phi = kernel_shap_tabular(model, batch, background, sizes, device=device)
        phis.append(phi); Xs.append(tabular_vector(batch))
        perturb.append(shap_perturbation_drop(model, batch, phi, medians, sizes, 5, k, device))

        cam_fn = GradCAM3D(model, "mri")
        small = {kk: (v[:8] if torch.is_tensor(v) else v[:8]) for kk, v in batch.items()}
        small = {kk: (v.to(device) if torch.is_tensor(v) else v) for kk, v in small.items()}
        cams = cam_fn(small)
        cr, ar = deletion_curve(model, small, cams, step=cfg["explain"]["deletion_step"], order="relevance", device=device)
        cq, aq = deletion_curve(model, small, cams, step=cfg["explain"]["deletion_step"], order="random", seed=k, device=device)
        del_rel.append(ar); del_rnd.append(aq)
        if args.region_masks:
            ad = np.load(Path(args.region_masks) / "ad_regions.npy"); pd_ = np.load(Path(args.region_masks) / "pd_regions.npy")
            for i in range(len(cams)):
                region = pd_ if int(small["label"][i]) == CLASSES.index("PD") else ad
                gc_mass.append(gradcam_region_mass(cams[i], region))
        if k == 0:
            for i in range(min(4, len(cams))):
                plot_gradcam_slices(small["mri"][i, 0].cpu().numpy(), cams[i], out / f"gradcam_example_{i}.png",
                                    title=CLASSES[int(small["label"][i])])
            fr = np.arange(0, 1 + 1e-9, cfg["explain"]["deletion_step"])
            plot_deletion_curves(fr, cr.mean(1), cq.mean(1), out / "deletion_curves_fold1.png")

    S, A = np.mean(sims, 0), np.mean(atts, 0)
    plot_modality_matrix(S, out / "embedding_similarity.png", "Cosine similarity C_ij")
    plot_modality_matrix(A, out / "last_layer_attention.png", "Attention weights (rows sum to 1)")
    phi_all, X_all = np.concatenate(phis), np.concatenate(Xs)
    plot_shap_summary(phi_all, X_all, names, out / "shap_summary.png")
    e_shap = shap_modality_share(phi_all, sizes)
    e_att = {m: float(A[:, i].mean()) for i, m in enumerate(MODALITIES)}
    e_gc = {"mri": float(np.mean(gc_mass))} if gc_mass else {}
    w = cfg["explain"]["combined_weights"]
    summary = {"embedding_similarity": S, "attention": A, "e_shap": e_shap, "e_attention": e_att, "e_gradcam": e_gc,
               "combined_score": combined_explanation_score(e_shap, e_gc, e_att, w),
               "deletion_auc_gradcam": [float(np.mean(del_rel)), float(np.std(del_rel))],
               "deletion_auc_random": [float(np.mean(del_rnd)), float(np.std(del_rnd))],
               "shap_perturbation": pd.DataFrame(perturb).mean().to_dict(),
               "mean_abs_shap": dict(zip(names, np.abs(phi_all).sum(-1).mean(0)))}
    save_json(summary, out / "explanation_summary.json")
    print({k: summary[k] for k in ["deletion_auc_gradcam", "deletion_auc_random", "shap_perturbation"]})


if __name__ == "__main__":
    main()
