
from __future__ import annotations

from typing import Callable

import numpy as np

def harrell_c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Concordance of risk scores with event order (higher risk -> earlier event); ties in risk count 0.5."""
    time, event, risk = map(np.asarray, (time, event, risk))
    num, den = 0.0, 0.0
    for i in np.where(event == 1)[0]:
        comparable = time > time[i]
        if not comparable.any():
            continue
        den += comparable.sum()
        num += (risk[i] > risk[comparable]).sum() + 0.5 * (risk[i] == risk[comparable]).sum()
    return num / den if den > 0 else float("nan")



def kaplan_meier(time: np.ndarray, event: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Kaplan-Meier survival estimate returned as a right-continuous step function."""
    t_u = np.unique(time[event == 1])
    surv, s = [], 1.0
    for t in t_u:
        n_risk = (time >= t).sum()
        d = ((time == t) & (event == 1)).sum()
        s *= 1.0 - d / max(n_risk, 1)
        surv.append(s)
    surv = np.array(surv)

    def f(x):
        x = np.atleast_1d(x)
        idx = np.searchsorted(t_u, x, side="right") - 1
        return np.where(idx >= 0, surv[np.clip(idx, 0, None)] if len(surv) else 1.0, 1.0)
    return f


def censoring_survival(time: np.ndarray, event: np.ndarray):
    
    return kaplan_meier(time, 1 - event)


def breslow_baseline_hazard(time: np.ndarray, event: np.ndarray, risk: np.ndarray):
    
    t_u = np.unique(time[event == 1])
    exp_r = np.exp(risk - risk.max())
    shift = risk.max()
    inc = []
    for t in t_u:
        d = ((time == t) & (event == 1)).sum()
        inc.append(d / exp_r[time >= t].sum())
    cum = np.cumsum(inc) * np.exp(-shift)

    def H0(x):
        x = np.atleast_1d(x)
        idx = np.searchsorted(t_u, x, side="right") - 1
        return np.where(idx >= 0, cum[np.clip(idx, 0, None)] if len(cum) else 0.0, 0.0)
    return H0


def progression_probability(H0, risk: np.ndarray, tau: float) -> np.ndarray:
    return 1.0 - np.exp(-H0(np.array([tau]))[0] * np.exp(risk))


def nelson_aalen(time: np.ndarray, event: np.ndarray, grid: np.ndarray) -> np.ndarray:
    t_u = np.unique(time[event == 1])
    cum, out = 0.0, []
    steps = {}
    for t in t_u:
        cum += ((time == t) & (event == 1)).sum() / max((time >= t).sum(), 1)
        steps[t] = cum
    keys = np.array(list(steps.keys()))
    vals = np.array(list(steps.values()))
    for g in grid:
        idx = np.searchsorted(keys, g, side="right") - 1
        out.append(vals[idx] if idx >= 0 else 0.0)
    return np.array(out)


def mean_predicted_cumulative_hazard(H0, risk: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Group-level predicted cumulative hazard, averaged over test participants."""
    return np.array([np.mean(H0(np.array([g]))[0] * np.exp(risk)) for g in grid])


# --------------------------------------------------------------------------- IPCW-based metrics
def ipcw_weights(time, event, tau, G):
    """w_i = I(T_i <= tau, d_i = 1) / G(T_i-) + I(T_i > tau) / G(tau); censored before tau -> 0."""
    eps = 1e-8
    g_t = G(np.maximum(time - 1e-9, 0))
    g_tau = G(np.array([tau]))[0]
    w = np.zeros_like(time, dtype=float)
    ev = (time <= tau) & (event == 1)
    w[ev] = 1.0 / np.maximum(g_t[ev], eps)
    w[time > tau] = 1.0 / max(g_tau, eps)
    return w


def ipcw_mae_rmse(time, event, prob_tau, tau, G) -> tuple[float, float]:
    w = ipcw_weights(time, event, tau, G)
    status = ((time <= tau) & (event == 1)).astype(float)
    err = prob_tau - status
    mae = np.sum(w * np.abs(err)) / max(w.sum(), 1e-12)
    rmse = np.sqrt(np.sum(w * err ** 2) / max(w.sum(), 1e-12))
    return float(mae), float(rmse)


def time_dependent_auc(time, event, risk, tau, G) -> float:
    """Cumulative/dynamic AUC(tau): cases T<=tau with event (IPCW-weighted) vs controls T>tau."""
    cases = (time <= tau) & (event == 1)
    controls = time > tau
    if cases.sum() == 0 or controls.sum() == 0:
        return float("nan")
    w = 1.0 / np.maximum(G(np.maximum(time[cases] - 1e-9, 0)), 1e-8)
    rc, rn = risk[cases], risk[controls]
    conc = (rc[:, None] > rn[None, :]).astype(float) + 0.5 * (rc[:, None] == rn[None, :])
    return float((w[:, None] * conc).sum() / (w.sum() * len(rn)))


def brier_score(time, event, prob_event_t, t, G) -> float:
    w = ipcw_weights(time, event, t, G)
    status = ((time <= t) & (event == 1)).astype(float)
    return float(np.sum(w * (status - prob_event_t) ** 2) / len(time))


def integrated_brier_score(time, event, H0, risk, G, t_min=6.0, t_max=36.0, n=31) -> float:
    grid = np.linspace(t_min, t_max, n)
    bs = [brier_score(time, event, 1.0 - np.exp(-H0(np.array([g]))[0] * np.exp(risk)), g, G) for g in grid]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(bs, grid) / (t_max - t_min))


def calibration_slope(time, event, risk, max_iter=50) -> float:
    """Slope of the linear predictor in a one-covariate Cox model refitted on the evaluation set
    (1 = perfectly calibrated spread of risk; < 1 = over-dispersed predictions)."""
    beta = 0.0
    order = np.argsort(-time)
    t, e, x = time[order], event[order], risk[order]
    for _ in range(max_iter):
        ex = np.exp(beta * x - np.max(beta * x))
        s0, s1, s2 = np.cumsum(ex), np.cumsum(ex * x), np.cumsum(ex * x * x)
        grad, hess = 0.0, 0.0
        for i in np.where(e == 1)[0]:
            j = np.max(np.where(t >= t[i])[0])
            m1 = s1[j] / s0[j]
            grad += x[i] - m1
            hess -= s2[j] / s0[j] - m1 ** 2
        if hess == 0:
            break
        step = grad / hess
        beta -= step
        if abs(step) < 1e-8:
            break
    return float(beta)


# --------------------------------------------------------------------------- bootstrap
def bootstrap_ci(fn: Callable, arrays: tuple, n_boot=1000, alpha=0.05, seed=0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    point = fn(*arrays)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if vals else (np.nan, np.nan)
    return float(point), float(lo), float(hi)


def prepare_fold_endpoint(train: dict, test: dict, tau=36.0, tau2=24.0, ibs_grid=None) -> dict:

    ibs_grid = np.linspace(6.0, 36.0, 31) if ibs_grid is None else ibs_grid
    mu = train["risk"].mean() if len(train["risk"]) else 0.0  # removes fold-specific offsets of the risk score
    H0 = breslow_baseline_hazard(train["time"], train["event"], train["risk"] - mu)
    G = censoring_survival(train["time"], train["event"])
    t, e, r = test["time"], test["event"], test["risk"] - mu
    status = lambda h: ((t <= h) & (e == 1)).astype(float)
    brier = np.stack([ipcw_weights(t, e, g, G) * (status(g) - (1 - np.exp(-H0(np.array([g]))[0] * np.exp(r)))) ** 2
                      for g in ibs_grid], 1)
    case_w = lambda h: np.where((t <= h) & (e == 1), 1.0 / np.maximum(G(np.maximum(t - 1e-9, 0)), 1e-8), 0.0)
    return {"time": t, "event": e, "risk": r, "prob_tau": progression_probability(H0, r, tau),
            "w_tau": ipcw_weights(t, e, tau, G), "status_tau": status(tau), "case_w_tau": case_w(tau),
            "case_w_tau2": case_w(tau2), "brier": brier, "ibs_grid": ibs_grid, "H0": H0}


def _weighted_mae(status, prob, w):
    return float(np.sum(w * np.abs(prob - status)) / max(w.sum(), 1e-12))


def _weighted_rmse(status, prob, w):
    return float(np.sqrt(np.sum(w * (prob - status) ** 2) / max(w.sum(), 1e-12)))


def _weighted_td_auc(time, risk, case_w, tau):
    cases, controls = case_w > 0, time > tau
    if cases.sum() == 0 or controls.sum() == 0:
        return float("nan")
    rc, rn, w = risk[cases], risk[controls], case_w[cases]
    conc = (rc[:, None] > rn[None, :]).astype(float) + 0.5 * (rc[:, None] == rn[None, :])
    return float((w[:, None] * conc).sum() / (w.sum() * len(rn)))


def evaluate_endpoint(parts: list[dict], tau=36.0, tau2=24.0, n_boot=1000, seed=0) -> dict:
    """Pool the per-fold prepared quantities and compute every survival metric with bootstrap 95% CIs."""
    cat = lambda k: np.concatenate([p[k] for p in parts])
    t, e, r = cat("time"), cat("event"), cat("risk")
    pt, wt, st = cat("prob_tau"), cat("w_tau"), cat("status_tau")
    cw, cw2, brier = cat("case_w_tau"), cat("case_w_tau2"), np.concatenate([p["brier"] for p in parts])
    grid = parts[0]["ibs_grid"]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    ibs_fn = lambda b: float(trapezoid(b.mean(0), grid) / (grid[-1] - grid[0]))
    return {
        "n": int(len(t)), "events": int(e.sum()),
        "c_index": bootstrap_ci(harrell_c_index, (t, e, r), n_boot, seed=seed),
        "td_auc_tau": bootstrap_ci(lambda a, b, c: _weighted_td_auc(a, b, c, tau), (t, r, cw), n_boot, seed=seed),
        "td_auc_tau2": _weighted_td_auc(t, r, cw2, tau2),
        "ipcw_mae": bootstrap_ci(_weighted_mae, (st, pt, wt), n_boot, seed=seed),
        "ipcw_rmse": bootstrap_ci(_weighted_rmse, (st, pt, wt), n_boot, seed=seed),
        "calibration_slope": bootstrap_ci(calibration_slope, (t, e, r), n_boot, seed=seed),
        "ibs": ibs_fn(brier),
    }
