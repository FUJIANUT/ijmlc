"""Invariant-learning and unlabeled-target domain-adaptation baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge


def fit_predict_anchor(
    train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], anchors: list[str],
    *, rho: float = 10.0, ridge: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear anchor regression ||r||^2 + (rho - 1)||P_Z r||^2 with anchor strength rho >= 1."""
    x, y = train_df[features].to_numpy(float), train_df["Y"].to_numpy(float)
    z, xt = train_df[anchors].to_numpy(float), test_df[features].to_numpy(float)
    xm, ym, zm = x.mean(0), float(y.mean()), z.mean(0)
    xc, yc, zc = x - xm, y - ym, z - zm
    ztz_inv = np.linalg.pinv(zc.T @ zc + 1e-8 * np.eye(zc.shape[1]))
    xz = xc.T @ zc
    sys_mat = xc.T @ xc + (rho - 1.0) * (xz @ ztz_inv @ xz.T) + ridge * np.eye(xc.shape[1])
    rhs = xc.T @ yc + (rho - 1.0) * (xz @ ztz_inv @ (zc.T @ yc))
    coef = np.linalg.lstsq(sys_mat, rhs, rcond=None)[0]
    b0 = ym - float(xm @ coef)
    return b0 + x @ coef, b0 + xt @ coef


def fit_predict_iw_ridge(
    train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], *, ridge: float = 1e-4
) -> tuple[np.ndarray, np.ndarray]:
    """Covariate-shift importance-weighted ridge regression using unlabeled target features."""
    xs, ys = train_df[features].to_numpy(float), train_df["Y"].to_numpy(float)
    xt = test_df[features].to_numpy(float)
    x_all = np.vstack([xs, xt])
    mu, sd = x_all.mean(0), np.where(x_all.std(0) < 1e-8, 1.0, x_all.std(0))
    dom_y = np.concatenate([np.zeros(len(xs)), np.ones(len(xt))])
    clf = LogisticRegression(C=1.0, max_iter=500).fit((x_all - mu) / sd, dom_y)
    prob_t = np.clip(clf.predict_proba((xs - mu) / sd)[:, 1], 1e-3, 1.0 - 1e-3)
    weights = np.clip((prob_t / (1.0 - prob_t)) * (len(xs) / max(len(xt), 1)), 0.05, 20.0)
    reg = Ridge(alpha=ridge).fit(xs, ys, sample_weight=weights)
    return reg.predict(xs), reg.predict(xt)


def fit_predict_coral(
    train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], *, ridge: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """CORAL second-order covariance alignment from source features to unlabeled target features."""
    xs, ys = train_df[features].to_numpy(float), train_df["Y"].to_numpy(float)
    xt = test_df[features].to_numpy(float)
    ms, mt = xs.mean(0), xt.mean(0)
    d = xs.shape[1]
    cs = np.cov(xs - ms, rowvar=False).reshape(d, d) + 1e-4 * np.eye(d)
    ct = np.cov(xt - mt, rowvar=False).reshape(d, d) + 1e-4 * np.eye(d)
    xs_aligned = (xs - ms) @ np.real(fractional_matrix_power(cs, -0.5)) @ np.real(fractional_matrix_power(ct, 0.5)) + mt
    reg = Ridge(alpha=ridge).fit(xs_aligned, ys)
    return reg.predict(xs_aligned), reg.predict(xt)


def fit_predict_envnorm(
    train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], *, ridge: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Per-environment feature standardization using unlabeled target moments."""
    xs, ys = train_df[features].to_numpy(float), train_df["Y"].to_numpy(float)
    xt = test_df[features].to_numpy(float)
    sds = np.where(xs.std(0) < 1e-8, 1.0, xs.std(0))
    sdt = np.where(xt.std(0) < 1e-8, 1.0, xt.std(0))
    reg = Ridge(alpha=ridge).fit((xs - xs.mean(0)) / sds, ys)
    return reg.predict((xs - xs.mean(0)) / sds), reg.predict((xt - xt.mean(0)) / sdt)


def fit_predict_multisource(
    source_dfs: list[pd.DataFrame], test_df: pd.DataFrame, features: list[str], kind: str, *, penalty: float = 10.0
) -> np.ndarray:
    """Fit IRMv1, V-REx, or GroupDRO linear predictor across multiple labeled source environments."""
    mats = [(np.column_stack([np.ones(len(d)), d[features].to_numpy(float)]), d["Y"].to_numpy(float)) for d in source_dfs]
    x_pool = np.vstack([m[0] for m in mats])
    y_pool = np.concatenate([m[1] for m in mats])
    w0 = np.linalg.lstsq(x_pool, y_pool, rcond=None)[0]

    def obj(w: np.ndarray) -> float:
        risks, irm_pens = [], []
        for xe, ye in mats:
            pred = xe @ w
            err = pred - ye
            risks.append(float(np.mean(err**2)))
            irm_pens.append(float(2.0 * np.mean(pred * err)) ** 2)
        r_arr = np.array(risks)
        reg = 1e-6 * float(np.sum(w[1:] ** 2))
        if kind == "irm":
            return float(r_arr.mean() + penalty * np.mean(irm_pens) + reg)
        if kind == "vrex":
            return float(r_arr.mean() + penalty * np.var(r_arr) + reg)
        if kind == "groupdro":
            m_max = float(r_arr.max())
            return float(m_max + 0.05 * np.log(np.mean(np.exp((r_arr - m_max) / 0.05))) + reg)
        raise ValueError(f"Unknown multisource kind: {kind}")

    w_hat = minimize(obj, w0, method="BFGS", options={"maxiter": 400}).x
    xt = np.column_stack([np.ones(len(test_df)), test_df[features].to_numpy(float)])
    return xt @ w_hat
