"""Residualization operators and held-out target diagnostic D1."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from prism.metrics import partial_corr


def _context_cols(df: pd.DataFrame) -> list[str]:
    if "L" in df.columns:
        return ["L"]
    l_cols = [c for c in df.columns if c.startswith("L_")]
    return l_cols if l_cols else ["H"]


def _fit_action_coef(df: pd.DataFrame, cols: list[str]) -> float:
    design = df[cols + ["A"]].to_numpy(dtype=float)
    model = LinearRegression().fit(design, df["M"].to_numpy(dtype=float))
    return float(model.coef_[-1])


def add_naive_residual(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regress M on A alone within each environment (unadjusted residualization)."""
    tr, te = train_df.copy(), test_df.copy()
    for df in (tr, te):
        tau = float(LinearRegression().fit(df[["A"]].to_numpy(dtype=float), df["M"].to_numpy(dtype=float)).coef_[0])
        df["M_naive_res"] = df["M"] - tau * df["A"]
    return tr, te


def add_source_prism_residual(
    train_df: pd.DataFrame, test_df: pd.DataFrame, *, strength: float = 1.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate partial action coefficient in source only and apply to both environments."""
    tr, te = train_df.copy(), test_df.copy()
    tau_s = _fit_action_coef(tr, _context_cols(tr))
    for df in (tr, te):
        df["M_source_prism_res"] = df["M"] - strength * tau_s * df["A"]
    return tr, te


def add_causality_aware_residual(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chaibub Neto (2021): estimate action effect from source regression of M on (Y, A)."""
    tr, te = train_df.copy(), test_df.copy()
    design = tr[["Y", "A"]].to_numpy(dtype=float)
    tau_ca = float(LinearRegression().fit(design, tr["M"].to_numpy(dtype=float)).coef_[-1])
    for df in (tr, te):
        df["M_ca_res"] = df["M"] - tau_ca * df["A"]
    return tr, te


def add_prism_residual(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    strength: float = 1.0,
    cross_fit: bool = False,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct environment-specific PRISM residuals (full-sample or 2-fold cross-fitted)."""
    tr, te = train_df.copy(), test_df.copy()
    rng = np.random.default_rng(seed)
    for df in (tr, te):
        cols = _context_cols(df)
        if not cross_fit or len(df) < 10:
            tau = _fit_action_coef(df, cols)
            df["M_prism_res"] = df["M"] - strength * tau * df["A"]
        else:
            idx = rng.permutation(len(df))
            f1, f2 = idx[: len(df) // 2], idx[len(df) // 2 :]
            mres = np.empty(len(df), dtype=float)
            for fit_idx, eval_idx in ((f1, f2), (f2, f1)):
                tau = _fit_action_coef(df.iloc[fit_idx], cols)
                mres[eval_idx] = df["M"].to_numpy(dtype=float)[eval_idx] - strength * tau * df["A"].to_numpy(dtype=float)[eval_idx]
            df["M_prism_res"] = mres
    return tr, te


def compute_split_d1(target_df: pd.DataFrame, *, strength: float = 1.0, seed: int = 0) -> dict[str, float]:
    """Compute held-out partial correlation |corr(M_res, A | L)| vs in-sample normal-equation zero."""
    cols = _context_cols(target_df)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(target_df))
    cal, val = target_df.iloc[idx[: len(idx) // 2]], target_df.iloc[idx[len(idx) // 2 :]]
    tau_cal = _fit_action_coef(cal, cols)
    tau_all = _fit_action_coef(target_df, cols)
    return {
        "raw_target_pcorr": abs(partial_corr(val["M"], val["A"], val[cols])),
        "heldout_d1": abs(partial_corr(val["M"] - strength * tau_cal * val["A"], val["A"], val[cols])),
        "insample_d1": abs(partial_corr(target_df["M"] - strength * tau_all * target_df["A"], target_df["A"], target_df[cols])),
        "tau_cal": tau_cal,
    }
