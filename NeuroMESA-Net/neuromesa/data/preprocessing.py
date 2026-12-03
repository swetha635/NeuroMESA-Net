
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

# Reference regions used for SUVR, per tracer
REFERENCE_REGION = {
    "FDG": "cerebellar_grey",
    "AV45": "cerebellar_grey",
    "PIB": "cerebellar_grey",
    "FBB": "cerebellar_grey",
    "DATSCAN": "occipital_cortex",
}


def load_nifti(path: str | Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    import nibabel as nib
    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(dtype=np.float32))
    if data.ndim == 4:
        data = data.mean(axis=-1)
    return data, tuple(float(z) for z in img.header.get_zooms()[:3])


def resample_volume(vol: np.ndarray, spacing: tuple[float, float, float], target_mm: float = 1.5,
                    order: int = 1) -> np.ndarray:
    zoom = [s / target_mm for s in spacing]
    return ndimage.zoom(vol, zoom, order=order).astype(np.float32)


def crop_or_pad(vol: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=np.float32)
    src, dst = [], []
    for s, t in zip(vol.shape, shape):
        if s >= t:
            a = (s - t) // 2
            src.append(slice(a, a + t)); dst.append(slice(0, t))
        else:
            a = (t - s) // 2
            src.append(slice(0, s)); dst.append(slice(a, a + s))
    out[tuple(dst)] = vol[tuple(src)]
    return out


def zscore_in_mask(vol: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    m = vol > 0 if mask is None else mask.astype(bool)
    if m.sum() < 10:
        return vol
    mu, sd = vol[m].mean(), vol[m].std() + 1e-6
    out = np.zeros_like(vol)
    out[m] = (vol[m] - mu) / sd
    return out


def suvr(vol: np.ndarray, reference_mask: np.ndarray) -> np.ndarray:
    ref = vol[reference_mask.astype(bool)]
    ref_mean = float(ref.mean()) if ref.size else float(vol[vol > 0].mean())
    return (vol / (ref_mean + 1e-6)).astype(np.float32)


def preprocess_t1(path: str | Path, shape=(128, 128, 128), target_mm: float = 1.5,
                  brain_mask_path: str | Path | None = None) -> np.ndarray:
    vol, spacing = load_nifti(path)
    mask = None
    if brain_mask_path is not None:
        mask, _ = load_nifti(brain_mask_path)
        mask = crop_or_pad(resample_volume(mask, spacing, target_mm, order=0), shape) > 0.5
    vol = crop_or_pad(resample_volume(vol, spacing, target_mm), shape)
    return zscore_in_mask(vol, mask)


def preprocess_functional(path: str | Path, tracer: str, reference_mask_path: str | Path,
                          shape=(128, 128, 128), target_mm: float = 1.5) -> np.ndarray:
    """PET or DaTscan SPECT -> SUVR volume with a tracer-appropriate reference region."""
    if str(tracer).upper() not in REFERENCE_REGION:
        raise ValueError(f"Unknown tracer {tracer}")
    vol, spacing = load_nifti(path)
    ref, _ = load_nifti(reference_mask_path)
    vol = crop_or_pad(resample_volume(vol, spacing, target_mm), shape)
    ref = crop_or_pad(resample_volume(ref, spacing, target_mm, order=0), shape) > 0.5
    return suvr(vol, ref)


def cache_volume(vol: np.ndarray, out_path: str | Path) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, vol.astype(np.float16))
    return str(out_path)


@dataclass
class TabularScaler:
    """Z-score scaler fitted on the training split only; missing values stay NaN
    (they are handled by the availability mask, not imputed)."""
    columns: list[str]
    mean_: dict = field(default_factory=dict)
    std_: dict = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "TabularScaler":
        for c in self.columns:
            x = pd.to_numeric(df[c], errors="coerce")
            self.mean_[c] = float(np.nanmean(x)) if x.notna().any() else 0.0
            sd = float(np.nanstd(x)) if x.notna().sum() > 1 else 1.0
            self.std_[c] = sd if sd > 1e-8 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in self.columns:
            out[c] = (pd.to_numeric(out[c], errors="coerce") - self.mean_[c]) / self.std_[c]
        return out

    def state_dict(self) -> dict:
        return {"columns": self.columns, "mean": self.mean_, "std": self.std_}

    @classmethod
    def from_state(cls, state: dict) -> "TabularScaler":
        obj = cls(state["columns"])
        obj.mean_, obj.std_ = state["mean"], state["std"]
        return obj
