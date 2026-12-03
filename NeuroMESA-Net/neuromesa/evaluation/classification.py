
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from neuromesa import CLASSES


def restrict_to_classes(proba: np.ndarray, present: list[int]) -> np.ndarray:
    """Class reduction for external cohorts: renormalise the four-class probabilities over the
    classes present in the cohort; the arg-max is then taken over those classes (no threshold change)."""
    p = np.zeros_like(proba)
    p[:, present] = proba[:, present]
    return p / p.sum(1, keepdims=True).clip(min=1e-12)


def diagnostic_metrics(y: np.ndarray, proba: np.ndarray, classes: list[int] | None = None) -> dict:
    classes = classes if classes is not None else sorted(np.unique(y).tolist())
    pred = np.array(classes)[proba[:, classes].argmax(1)]
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=classes, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y, proba[:, classes] / proba[:, classes].sum(1, keepdims=True), labels=classes,
                            multi_class="ovr", average="macro") if len(classes) > 2 else \
            roc_auc_score(y == classes[1], proba[:, classes[1]] / proba[:, classes].sum(1))
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y, pred, labels=classes)
    tn_rate = []
    for k in range(len(classes)):
        tn = cm.sum() - cm[k, :].sum() - cm[:, k].sum() + cm[k, k]
        fp = cm[:, k].sum() - cm[k, k]
        tn_rate.append(tn / max(tn + fp, 1))
    return {"accuracy": 100 * (pred == y).mean(), "precision": 100 * p, "recall": 100 * r, "f1": 100 * f,
            "roc_auc": auc, "sensitivity": 100 * r, "specificity": 100 * float(np.mean(tn_rate)), "n": int(len(y))}


def per_class_metrics(y: np.ndarray, proba: np.ndarray, classes: list[int] | None = None) -> pd.DataFrame:
    classes = classes if classes is not None else sorted(np.unique(y).tolist())
    pred = np.array(classes)[proba[:, classes].argmax(1)]
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    aucs = []
    for c in classes:
        try:
            aucs.append(roc_auc_score(y == c, proba[:, c]))
        except ValueError:
            aucs.append(float("nan"))
    df = pd.DataFrame({"class": [CLASSES[c] for c in classes], "support": s, "precision": 100 * p,
                       "recall": 100 * r, "f1": 100 * f, "roc_auc": aucs})
    macro = {"class": "macro", "support": int(s.sum()), "precision": df.precision.mean(), "recall": df.recall.mean(),
             "f1": df.f1.mean(), "roc_auc": np.nanmean(aucs)}
    return pd.concat([df, pd.DataFrame([macro])], ignore_index=True)


def confusion_table(y: np.ndarray, proba: np.ndarray, classes: list[int]) -> pd.DataFrame:
    pred = np.array(classes)[proba[:, classes].argmax(1)]
    cm = confusion_matrix(y, pred, labels=classes)
    names = [CLASSES[c] for c in classes]
    df = pd.DataFrame(cm, index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names])
    df["recall"] = 100 * np.diag(cm) / cm.sum(1).clip(min=1)
    prec = 100 * np.diag(cm) / cm.sum(0).clip(min=1)
    df.loc["precision"] = list(prec) + [100 * np.trace(cm) / cm.sum()]
    return df


def fold_summary(fold_metrics: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(fold_metrics)
    out = df.copy()
    out.loc["mean"] = df.mean(numeric_only=True)
    out.loc["sd"] = df.std(numeric_only=True, ddof=1)
    return out


def consistency_check(y: np.ndarray, proba: np.ndarray) -> dict:
    """Support-weighted recall must equal accuracy for pooled predictions; reports both and macro recall."""
    pcm = per_class_metrics(y, proba)
    body = pcm[pcm["class"] != "macro"]
    weighted = (body.recall * body.support).sum() / body.support.sum()
    acc = diagnostic_metrics(y, proba)["accuracy"]
    return {"accuracy": acc, "support_weighted_recall": weighted, "macro_recall": body.recall.mean(),
            "consistent": abs(acc - weighted) < 1e-6}
