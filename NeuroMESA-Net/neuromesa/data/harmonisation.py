
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _aprior(delta):
    m, s2 = np.mean(delta), np.var(delta, ddof=1)
    return (2 * s2 + m ** 2) / s2


def _bprior(delta):
    m, s2 = np.mean(delta), np.var(delta, ddof=1)
    return (m * s2 + m ** 3) / s2


def _it_sol(sdat, g_hat, d_hat, g_bar, t2, a, b, conv=1e-4, max_iter=200):
    n = np.sum(~np.isnan(sdat), axis=1)
    g_old, d_old = g_hat.copy(), d_hat.copy()
    for _ in range(max_iter):
        g_new = (t2 * n * g_hat + d_old * g_bar) / (t2 * n + d_old)
        resid = sdat - g_new[:, None]
        sum2 = np.nansum(resid ** 2, axis=1)
        d_new = (0.5 * sum2 + b) / (n / 2.0 + a - 1.0)
        change = max(np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-8)),
                     np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-8)))
        g_old, d_old = g_new, d_new
        if change < conv:
            break
    return g_old, d_old


@dataclass
class CNAnchoredComBat:
    features: list[str]
    batch_col: str = "site"
    covariates: list[str] = field(default_factory=lambda: ["age", "sex"])
    anchor_label: str = "CN"
    min_batch_size: int = 3

    def fit(self, df: pd.DataFrame) -> "CNAnchoredComBat":
        ref = df[df["diagnosis"] == self.anchor_label].copy()
        ref = ref.groupby(self.batch_col).filter(lambda g: len(g) >= self.min_batch_size)
        self.batches_ = sorted(ref[self.batch_col].unique().tolist())
        X = ref[self.features].to_numpy(dtype=float).T  # features x samples
        design_cov = self._covariate_matrix(ref)
        B = pd.get_dummies(ref[self.batch_col]).reindex(columns=self.batches_, fill_value=0).to_numpy(float)
        design = np.hstack([B, design_cov])
        self.beta_ = np.zeros((X.shape[0], design.shape[1]))
        for i in range(X.shape[0]):  # per-feature least squares with missing values ignored
            ok = ~np.isnan(X[i])
            if ok.sum() > design.shape[1]:
                self.beta_[i] = np.linalg.lstsq(design[ok], X[i, ok], rcond=None)[0]
        n_b = B.sum(axis=0)
        self.grand_mean_ = (self.beta_[:, : len(self.batches_)] @ (n_b / n_b.sum()))
        fitted = design @ self.beta_.T
        resid = X - fitted.T
        self.var_pooled_ = np.nanmean(resid ** 2, axis=1) + 1e-8
        self.cov_beta_ = self.beta_[:, len(self.batches_):]
        stand = (X - self.grand_mean_[:, None] - (design_cov @ self.cov_beta_.T).T) / np.sqrt(self.var_pooled_)[:, None]
        self.gamma_, self.delta_ = {}, {}
        g_hat = np.vstack([np.nanmean(stand[:, B[:, j] == 1], axis=1) for j in range(len(self.batches_))])
        with np.errstate(all="ignore"):
            d_hat = np.vstack([np.nan_to_num(np.nanvar(stand[:, B[:, j] == 1], axis=1, ddof=1), nan=1.0) + 1e-8
                               for j in range(len(self.batches_))])
        g_bar, t2 = g_hat.mean(axis=1), g_hat.var(axis=1, ddof=1) + 1e-8
        for j, b in enumerate(self.batches_):
            a_prior, b_prior = _aprior(d_hat[j]), _bprior(d_hat[j])
            g_star, d_star = _it_sol(stand[:, B[:, j] == 1], g_hat[j], d_hat[j], g_bar[j], t2[j], a_prior, b_prior)
            self.gamma_[b], self.delta_[b] = g_star, d_star
        self.cov_means_ = {c: float(np.nanmean(ref[c])) for c in self.covariates}
        return self

    def _covariate_matrix(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.covariates:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
            mu = getattr(self, "cov_means_", {}).get(c, np.nanmean(v))
            cols.append(np.where(np.isnan(v), mu, v))
        return np.column_stack(cols) if cols else np.zeros((len(df), 0))

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        X = df[self.features].to_numpy(dtype=float).T
        cov_term = (self._covariate_matrix(df) @ self.cov_beta_.T).T
        stand = (X - self.grand_mean_[:, None] - cov_term) / np.sqrt(self.var_pooled_)[:, None]
        adj = stand.copy()
        for k, b in enumerate(df[self.batch_col].to_numpy()):
            if b in self.gamma_:
                adj[:, k] = (stand[:, k] - self.gamma_[b]) / np.sqrt(self.delta_[b])
        Xh = adj * np.sqrt(self.var_pooled_)[:, None] + self.grand_mean_[:, None] + cov_term
        out[self.features] = Xh.T
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
