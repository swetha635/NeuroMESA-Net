
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from neuromesa import MODALITIES

TAB = ("clinical", "biomarker", "cognitive")


def _single(batch: dict, i: int) -> dict:
    return {k: (v[i:i + 1] if torch.is_tensor(v) else [v[i]]) for k, v in batch.items()}


# ----------------------------------------------------------------------------- Grad-CAM
class GradCAM3D:
    """L = ReLU(sum_k alpha_k A_k), alpha_k = spatial mean of d y_c / d A_k, on the last MRI (or PET) stage."""

    def __init__(self, model, modality: str = "mri"):
        self.model = model
        layer = (model.mri_encoder if modality == "mri" else model.pet_encoder).layer4
        self.acts, self.grads = None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))
        self.modality = modality

    def __call__(self, batch: dict, target_class: int | None = None) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        out = self.model(batch)
        cls = out["logits"].argmax(1) if target_class is None else torch.full((out["logits"].shape[0],), target_class)
        out["logits"].gather(1, cls.view(-1, 1).to(out["logits"].device)).sum().backward()
        alpha = self.grads.mean(dim=(2, 3, 4), keepdim=True)
        cam = F.relu((alpha * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=batch[self.modality].shape[2:], mode="trilinear", align_corners=False)
        cam = cam / cam.flatten(1).max(1)[0].view(-1, 1, 1, 1, 1).clamp_min(1e-8)
        return cam[:, 0].detach().cpu().numpy()


def gradcam_region_mass(cam: np.ndarray, region_mask: np.ndarray) -> float:
    """E_GradCAM: fraction of Grad-CAM mass inside an atlas-defined disease-relevant region."""
    return float((cam * region_mask).sum() / max(cam.sum(), 1e-8))


# ----------------------------------------------------------------------------- SHAP
def tabular_vector(batch: dict) -> np.ndarray:
    return torch.cat([batch[m] for m in TAB], 1).cpu().numpy()


def kernel_shap_tabular(model, batch: dict, background: np.ndarray, feature_sizes: dict, n_samples: int = 512,
                        device="cpu") -> np.ndarray:
    """KernelSHAP over the raw tabular inputs (clinical, biomarker, cognitive), imaging inputs held fixed.
    Returns phi with shape (participants, features, classes)."""
    import shap
    sizes = [feature_sizes[m] for m in TAB]
    model.eval().to(device)
    phis = []
    for i in range(batch["mri"].shape[0]):
        one = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _single(batch, i).items()}

        def f(x: np.ndarray) -> np.ndarray:
            x = torch.as_tensor(x, dtype=torch.float32, device=device)
            n = x.shape[0]
            b = {k: (v.expand(n, *v.shape[1:]) if torch.is_tensor(v) else v * n) for k, v in one.items()}
            parts = torch.split(x, sizes, dim=1)
            b.update({m: p for m, p in zip(TAB, parts)})
            with torch.no_grad():
                return torch.softmax(model(b)["logits"], 1).cpu().numpy()

        explainer = shap.KernelExplainer(f, background)
        sv = explainer.shap_values(tabular_vector(one), nsamples=n_samples, silent=True)
        sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)
        phis.append(sv.reshape(sv.shape[-2], sv.shape[-1]) if sv.ndim == 3 else sv)
    return np.stack(phis)


def shap_modality_share(phi: np.ndarray, feature_sizes: dict) -> dict:
    """E_SHAP: share of total absolute SHAP attribution per tabular modality."""
    mag = np.abs(phi).sum(-1).mean(0)
    edges = np.cumsum([0] + [feature_sizes[m] for m in TAB])
    tot = mag.sum() + 1e-12
    return {m: float(mag[edges[k]:edges[k + 1]].sum() / tot) for k, m in enumerate(TAB)}


# ----------------------------------------------------------------------------- attention
@torch.no_grad()
def attention_received(model, loader, device="cpu") -> np.ndarray:
    """Mean last-layer attention (head-averaged, rows sum to 1) over participants: M x M."""
    model.eval().to(device)
    acc, n = 0, 0
    for batch in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        w = model(b)["layer_attention"][-1]
        acc = acc + w.sum(0).cpu().numpy()
        n += w.shape[0]
    return acc / max(n, 1)


@torch.no_grad()
def embedding_similarity(model, loader, device="cpu") -> np.ndarray:
    """Average cosine similarity C_ij between aligned modality embeddings (not attention weights)."""
    from neuromesa.models.fusion import cross_modal_similarity
    model.eval().to(device)
    acc, n = 0, 0
    for batch in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        out = model(b)
        acc = acc + cross_modal_similarity(out["H_aligned"], b["availability"]).cpu().numpy() * out["H_aligned"].shape[0]
        n += out["H_aligned"].shape[0]
    return acc / max(n, 1)


def combined_explanation_score(e_shap: dict, e_gradcam: dict, e_attention: dict, weights=(1 / 3, 1 / 3, 1 / 3)) -> dict:
    """Per-modality descriptive summary in [0, 1]; missing components count as 0."""
    out = {}
    for m in MODALITIES:
        out[m] = weights[0] * e_shap.get(m, 0.0) + weights[1] * e_gradcam.get(m, 0.0) + weights[2] * e_attention.get(m, 0.0)
    return out


# ----------------------------------------------------------------------------- faithfulness
@torch.no_grad()
def deletion_curve(model, batch: dict, cams: np.ndarray, brain_mask: np.ndarray | None = None, step: float = 0.05,
                   order: str = "relevance", seed: int = 0, device="cpu") -> tuple[np.ndarray, float]:
    """Remove MRI voxels (set to the brain-mask mean) in steps of `step`, most relevant first (or random).
    Returns the curve of predicted-class probability and its normalised area (lower = more faithful)."""
    model.eval().to(device)
    b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    base = torch.softmax(model(b)["logits"], 1)
    cls = base.argmax(1)
    mri = b["mri"].clone()
    B = mri.shape[0]
    flat = mri.view(B, -1)
    mask = torch.ones_like(flat, dtype=torch.bool) if brain_mask is None else \
        torch.as_tensor(brain_mask.reshape(1, -1), device=device).bool().expand(B, -1)
    fill = (flat * mask).sum(1) / mask.sum(1).clamp_min(1)
    rng = np.random.default_rng(seed)
    orders = []
    for i in range(B):
        idx = np.where(mask[i].cpu().numpy())[0]
        rel = cams[i].reshape(-1)[idx]
        orders.append(idx[np.argsort(-rel)] if order == "relevance" else rng.permutation(idx))
    fractions = np.arange(0, 1 + 1e-9, step)
    curve = []
    for fr in fractions:
        x = flat.clone()
        for i in range(B):
            k = int(fr * len(orders[i]))
            if k:
                x[i, torch.as_tensor(orders[i][:k], device=device)] = fill[i]
        bb = dict(b, mri=x.view_as(mri))
        p = torch.softmax(model(bb)["logits"], 1).gather(1, cls.view(-1, 1)).squeeze(1)
        curve.append(p.cpu().numpy())
    curve = np.array(curve)  # steps x B
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    area = trapezoid(curve.mean(1), fractions) / max(base.gather(1, cls.view(-1, 1)).mean().item(), 1e-8)
    return curve, float(area)


@torch.no_grad()
def shap_perturbation_drop(model, batch: dict, phi: np.ndarray, medians: np.ndarray, feature_sizes: dict,
                           top_k: int = 5, seed: int = 0, device="cpu") -> dict:
    """Accuracy drop when each participant's top-k SHAP features (or k random ones) are set to training medians."""
    model.eval().to(device)
    sizes = [feature_sizes[m] for m in TAB]
    b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    X = tabular_vector(b)
    y = b["label"].cpu().numpy()
    rng = np.random.default_rng(seed)

    def acc(Xmod):
        parts = torch.split(torch.as_tensor(Xmod, dtype=torch.float32, device=device), sizes, 1)
        bb = dict(b, **{m: p for m, p in zip(TAB, parts)})
        return (model(bb)["logits"].argmax(1).cpu().numpy() == y).mean() * 100

    base = acc(X)
    imp = np.abs(phi).sum(-1)
    Xt, Xr = X.copy(), X.copy()
    for i in range(len(X)):
        top = np.argsort(-imp[i])[:top_k]
        rnd = rng.choice(X.shape[1], top_k, replace=False)
        Xt[i, top] = medians[top]
        Xr[i, rnd] = medians[rnd]
    return {"baseline_accuracy": base, "drop_top_k": base - acc(Xt), "drop_random_k": base - acc(Xr)}
