
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from neuromesa import CLASSES, MODALITIES

TABULAR_MODALITIES = ("clinical", "biomarker", "cognitive")


class MultimodalCohortDataset(Dataset):
    """
    Parameters
    ----------
    table        : participant table (already scaled / harmonised for this fold)
    feature_sets : {"clinical": [...], "biomarker": [...], "cognitive": [...]}
    endpoints    : progression endpoint names
    image_shape  : (D, H, W)
    train        : enables modality dropout
    modality_dropout : probability of dropping each non-MRI modality during training
    removed_modalities : modalities masked for every participant (ablation / external cohorts)
    volume_loader : callable(path) -> np.ndarray; defaults to np.load on cached .npy volumes
    """

    def __init__(self, table: pd.DataFrame, feature_sets: dict[str, Sequence[str]], endpoints: Sequence[str],
                 image_shape=(128, 128, 128), train: bool = False, modality_dropout: float = 0.2,
                 removed_modalities: Sequence[str] = (), include_reverters: bool = False,
                 volume_loader=None, seed: int = 0):
        self.t = table.reset_index(drop=True)
        self.features = {m: list(feature_sets[m]) for m in TABULAR_MODALITIES}
        self.endpoints = list(endpoints)
        self.shape = tuple(image_shape)
        self.train = train
        self.p_drop = modality_dropout
        self.removed = set(removed_modalities)
        self.include_reverters = include_reverters
        self.loader = volume_loader or (lambda p: np.load(p).astype(np.float32))
        self.rng = np.random.default_rng(seed)
        self.class_index = {c: i for i, c in enumerate(CLASSES)}

    def __len__(self) -> int:
        return len(self.t)

    def _volume(self, path) -> tuple[np.ndarray, bool]:
        if path is None or (isinstance(path, float) and np.isnan(path)) or path == "":
            return np.zeros(self.shape, np.float32), False
        return self.loader(path), True

    def _tabular(self, row: pd.Series, cols: list[str]) -> tuple[np.ndarray, bool]:
        if not cols:
            return np.zeros(1, np.float32), False
        x = pd.to_numeric(row[cols], errors="coerce").to_numpy(np.float32)
        present = ~np.isnan(x)
        return np.where(present, x, 0.0).astype(np.float32), bool(present.any())

    def __getitem__(self, i: int) -> dict:
        r = self.t.iloc[i]
        mri, a_mri = self._volume(r.get("mri_npy"))
        pet, a_pet = self._volume(r.get("pet_npy"))
        tabs, avail = {}, {"mri": a_mri, "pet": a_pet}
        for m in TABULAR_MODALITIES:
            tabs[m], avail[m] = self._tabular(r, self.features[m])
        for m in self.removed:
            avail[m] = False
        if self.train and self.p_drop > 0:
            for m in MODALITIES[1:]:
                if avail[m] and self.rng.random() < self.p_drop:
                    avail[m] = False
        availability = torch.tensor([float(avail[m]) for m in MODALITIES])
        item = {
            "subject_id": r["subject_id"],
            "mri": torch.from_numpy(mri)[None] * availability[0],
            "pet": torch.from_numpy(pet)[None] * availability[1],
            "clinical": torch.from_numpy(tabs["clinical"]) * availability[2],
            "biomarker": torch.from_numpy(tabs["biomarker"]) * availability[3],
            "cognitive": torch.from_numpy(tabs["cognitive"]) * availability[4],
            "availability": availability,
            "label": torch.tensor(self.class_index.get(r["diagnosis"], -1), dtype=torch.long),
        }
        times, events, masks = [], [], []
        for ep in self.endpoints:
            at_risk = bool(r.get(f"{ep}_at_risk", False))
            rev = bool(r.get(f"{ep}_reverter", False))
            t = float(r.get(f"{ep}_time", 0.0) or 0.0)
            e = int(r.get(f"{ep}_event", 0) or 0)
            if rev and self.include_reverters:
                if ep == "CN_to_MCI":
                    fh = r.get(f"{ep}_first_hit", np.nan)
                    t, e = (float(fh) if not pd.isna(fh) else t), 1
            use = at_risk and (self.include_reverters or not rev)
            times.append(0.0 if np.isnan(t) else t)
            events.append(e)
            masks.append(float(use))
        item["time"] = torch.tensor(times, dtype=torch.float32)
        item["event"] = torch.tensor(events, dtype=torch.float32)
        item["at_risk"] = torch.tensor(masks, dtype=torch.float32)
        return item


def collate(batch: list[dict]) -> dict:
    out = {"subject_id": [b["subject_id"] for b in batch]}
    for k in batch[0]:
        if k != "subject_id":
            out[k] = torch.stack([b[k] for b in batch])
    return out


def event_stratified_sampler_weights(table: pd.DataFrame, endpoints: Sequence[str]) -> np.ndarray:
    """Sampling weights that up-weight participants with an observed event so that most
    mini-batches contain at least one event for the Cox partial likelihood."""
    has_event = np.zeros(len(table), bool)
    for ep in endpoints:
        col = f"{ep}_event"
        if col in table:
            has_event |= table[col].fillna(0).to_numpy(bool) & table[f"{ep}_at_risk"].fillna(False).to_numpy(bool)
    w = np.ones(len(table))
    if has_event.any():
        w[has_event] = (~has_event).sum() / max(has_event.sum(), 1) ** 0.5
    return w / w.sum()
