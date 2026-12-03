
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def make_subject_folds(df: pd.DataFrame, n_folds: int = 5, validation_fraction: float = 0.10,
                       seed: int = 42) -> pd.DataFrame:
    """Return a table subject_id, fold, role (train / val / test) for every fold.

    Stratification uses cohort x diagnosis so that every test fold contains
    ADNI and PPMI participants of every class in the original proportions.
    One row per participant, so no participant can appear in two roles of a fold.
    """
    subjects = df.drop_duplicates("subject_id").reset_index(drop=True)
    strata = (subjects["cohort"].astype(str) + "_" + subjects["diagnosis"].astype(str)).to_numpy()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []
    for fold, (tr_idx, te_idx) in enumerate(skf.split(subjects, strata)):
        tr_ids = subjects.loc[tr_idx, "subject_id"].to_numpy()
        tr_ids, va_ids = train_test_split(tr_ids, test_size=validation_fraction, random_state=seed + fold,
                                          stratify=strata[tr_idx])
        rows += [(s, fold, "train") for s in tr_ids]
        rows += [(s, fold, "val") for s in va_ids]
        rows += [(s, fold, "test") for s in subjects.loc[te_idx, "subject_id"]]
    folds = pd.DataFrame(rows, columns=["subject_id", "fold", "role"])
    _check_no_leakage(folds)
    return folds


def _check_no_leakage(folds: pd.DataFrame) -> None:
    dup = folds.groupby(["fold", "subject_id"]).size()
    if (dup > 1).any():
        raise RuntimeError("A participant appears in more than one role within a fold.")
    test_counts = folds[folds.role == "test"].groupby("subject_id").size()
    if (test_counts != 1).any():
        raise RuntimeError("Every participant must be tested exactly once across folds.")


def ids_for(folds: pd.DataFrame, fold: int, role: str) -> list[str]:
    return folds[(folds.fold == fold) & (folds.role == role)]["subject_id"].tolist()


def save_folds(folds: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(path, index=False)


def load_folds(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
