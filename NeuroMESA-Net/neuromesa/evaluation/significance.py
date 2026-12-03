
from __future__ import annotations

import numpy as np
from scipy import stats


def corrected_resampled_ttest(scores_a: np.ndarray, scores_b: np.ndarray, n_train: float, n_test: float) -> tuple[float, float]:
    """Nadeau & Bengio (2003): variance inflated by (1/k + n_test/n_train) for overlapping training sets."""
    d = np.asarray(scores_a, float) - np.asarray(scores_b, float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float("inf") if d.mean() != 0 else 0.0, 0.0 if d.mean() != 0 else 1.0
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def bootstrap_accuracy_difference(y, pred_a, pred_b, n_boot=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pred_a, pred_b))
    point = 100 * ((pa == y).mean() - (pb == y).mean())
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(100 * ((pa[i] == y[i]).mean() - (pb[i] == y[i]).mean()))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


# ---------------------------------------------------------------------------- DeLong
def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def _delong_components(scores: np.ndarray, positives: np.ndarray):
    """Fast DeLong (Sun & Xu, 2014) for k score vectors on the same samples."""
    pos, neg = scores[:, positives], scores[:, ~positives]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(np.concatenate([pos[r], neg[r]])) for r in range(k)])
    auc = tz[:, :m].sum(1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return auc, np.atleast_2d(cov)


def delong_macro_auc_test(y: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray, classes: list[int]) -> tuple[float, float]:
    """Difference in macro one-vs-rest AUC; the variance of the macro difference is the sum of the
    per-class DeLong variances of the AUC difference divided by K^2 (classes treated as independent)."""
    diffs, variances = [], []
    for c in classes:
        pos = (y == c)
        if pos.all() or (~pos).all():
            continue
        auc, cov = _delong_components(np.vstack([proba_a[:, c], proba_b[:, c]]), pos)
        diffs.append(auc[0] - auc[1])
        variances.append(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    k = len(diffs)
    d = float(np.mean(diffs))
    se = float(np.sqrt(np.sum(variances)) / k)
    z = d / se if se > 0 else 0.0
    return d, float(2 * stats.norm.sf(abs(z)))


def holm_adjust(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()
