
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def linear_probe(embeddings: np.ndarray, target: np.ndarray, n_splits=5, seed=0, n_boot=1000) -> dict:
    """L2-regularised logistic probe (5-fold CV) predicting cohort or scanner from frozen H_context.
    Returns balanced accuracy, its bootstrap 95% CI and the chance level."""
    target = np.asarray(target)
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    pred = np.empty_like(target)
    for tr, te in skf.split(embeddings, target):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        clf.fit(embeddings[tr], target[tr])
        pred[te] = clf.predict(embeddings[te])
    ba = balanced_accuracy_score(target, pred)
    rng = np.random.default_rng(seed)
    boots = [balanced_accuracy_score(target[i], pred[i]) for i in
             (rng.integers(0, len(target), len(target)) for _ in range(n_boot))]
    return {"balanced_accuracy": ba, "ci": tuple(np.percentile(boots, [2.5, 97.5])),
            "chance": 1.0 / len(np.unique(target)), "n": int(len(target))}


def tabular_shortcut_baselines(train: pd.DataFrame, test: pd.DataFrame, features: list[str],
                               label_col="diagnosis", classes=("CN", "MCI", "AD", "PD"), seed=0) -> dict:
    """Multinomial logistic regression and gradient boosting trained on scores only."""
    from xgboost import XGBClassifier
    cmap = {c: i for i, c in enumerate(classes)}
    ytr = train[label_col].map(cmap).to_numpy()
    yte = test[label_col].map(cmap).to_numpy()
    present = sorted(np.unique(ytr))
    remap = {c: i for i, c in enumerate(present)}
    Xtr, Xte = train[features].to_numpy(float), test[features].to_numpy(float)
    models = {
        "logistic_regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=5000)),
        "gradient_boosting": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9,
                                           colsample_bytree=0.9, eval_metric="mlogloss", random_state=seed),
    }
    out = {}
    for name, m in models.items():
        m.fit(Xtr, np.vectorize(remap.get)(ytr))
        proba = m.predict_proba(Xte)
        pred = np.array(present)[proba.argmax(1)]
        mci = cmap.get("MCI")
        out[name] = {
            "accuracy": 100 * (pred == yte).mean(),
            "macro_f1": 100 * f1_score(yte, pred, labels=present, average="macro", zero_division=0),
            "macro_auc": roc_auc_score(np.vectorize(remap.get)(yte), proba, multi_class="ovr", average="macro"),
            "mci_recall": 100 * recall_score(yte == mci, pred == mci, zero_division=0) if mci in present else np.nan,
            "proba": proba,
        }
    return out
