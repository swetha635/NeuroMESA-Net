
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neuromesa import MODALITIES

LABELS = ["MRI", "PET/SPECT", "Clinical", "Biomarker", "Cognitive"]


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return str(path)


def plot_training_curves(history: dict, path, metric="acc", fold: int | None = None):
    tr, va = history[f"train_{metric}"], history[f"val_{metric}"]
    ep = np.arange(1, len(tr) + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    scale = 100 if metric == "acc" else 1
    ax.plot(ep, np.array(tr) * scale, label="Training")
    ax.plot(ep, np.array(va) * scale, label="Validation")
    if history.get("best_epoch", -1) > 0:
        ax.axvline(history["best_epoch"], ls="--", c="grey", lw=1, label=f"Checkpoint (epoch {history['best_epoch']})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)" if metric == "acc" else "Loss")
    ax.set_title(f"Fold {fold}" if fold is not None else "")
    ax.legend()
    return _save(fig, path)


def plot_metric_bars(table: dict[str, dict], metrics: list[str], path, ylabel="Score"):
    names = list(table)
    x = np.arange(len(metrics))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(1.6 * len(metrics) + 2, 4))
    for k, n in enumerate(names):
        ax.bar(x + k * w, [table[n][m] for m in metrics], w, label=n)
    ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(metrics); ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_cumulative_hazard(grid, predicted: dict, observed: dict, path):
    fig, axes = plt.subplots(1, len(predicted), figsize=(4 * len(predicted), 3.5))
    axes = np.atleast_1d(axes)
    for ax, ep in zip(axes, predicted):
        ax.step(grid, observed[ep], where="post", label="Observed (Nelson-Aalen)")
        ax.plot(grid, predicted[ep], label="Predicted (mean)")
        ax.set_title(ep.replace("_", " ")); ax.set_xlabel("Months"); ax.set_ylabel("Cumulative hazard")
    axes[0].legend(fontsize=8)
    return _save(fig, path)


def plot_modality_matrix(matrix: np.ndarray, path, title="Cosine similarity", fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(5, 4.3))
    im = ax.imshow(matrix, cmap="viridis", vmin=matrix.min(), vmax=matrix.max())
    ax.set_xticks(range(len(LABELS))); ax.set_xticklabels(LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS))); ax.set_yticklabels(LABELS)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, fmt.format(matrix[i, j]), ha="center", va="center", color="w", fontsize=8)
    ax.set_title(title); fig.colorbar(im, ax=ax)
    return _save(fig, path)


def plot_shap_summary(phi: np.ndarray, X: np.ndarray, names: list[str], path, max_display=20):
    import shap
    vals = np.abs(phi).sum(-1) if phi.ndim == 3 else phi
    shap.summary_plot(vals, X, feature_names=names, show=False, max_display=max_display)
    fig = plt.gcf()
    return _save(fig, path)


def plot_gradcam_slices(volume: np.ndarray, cam: np.ndarray, path, axis=1, title=""):
    k = volume.shape[axis] // 2
    v = np.take(volume, k, axis=axis)
    c = np.take(cam, k, axis=axis)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(np.rot90(v), cmap="gray"); axes[0].set_title("Input")
    axes[1].imshow(np.rot90(c), cmap="jet"); axes[1].set_title("Grad-CAM")
    axes[2].imshow(np.rot90(v), cmap="gray"); axes[2].imshow(np.rot90(c), cmap="jet", alpha=0.4); axes[2].set_title("Overlay")
    for a in axes:
        a.axis("off")
    fig.suptitle(title)
    return _save(fig, path)


def plot_deletion_curves(fractions, relevance_curve, random_curve, path):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(fractions, relevance_curve, label="Grad-CAM order")
    ax.plot(fractions, random_curve, label="Random order")
    ax.set_xlabel("Fraction of voxels removed"); ax.set_ylabel("Predicted-class probability"); ax.legend()
    return _save(fig, path)
