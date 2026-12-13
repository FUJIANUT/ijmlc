"""Core PRISM evaluation entrypoints, neural predictor, and multi-source LOEO tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from prism.baselines import fit_predict_anchor, fit_predict_coral, fit_predict_envnorm, fit_predict_iw_ridge
from prism.metrics import corr, mse
from prism.residuals import (
    _context_cols, add_causality_aware_residual, add_naive_residual, add_prism_residual, add_source_prism_residual
)


@dataclass
class MethodResult:
    method: str
    scope: str
    target_mse: float
    train_mse: float
    ood_gap: float
    corr_res_s: float | None = None
    corr_res_a: float | None = None


def fit_predict_ridge(
    train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], *, ridge: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    reg = Ridge(alpha=ridge).fit(train_df[features].to_numpy(float), train_df["Y"].to_numpy(float))
    return reg.predict(train_df[features].to_numpy(float)), reg.predict(test_df[features].to_numpy(float))


def fit_predict_mlp(
    train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str], *, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    x, xt = train_df[features].to_numpy(float), test_df[features].to_numpy(float)
    mu, sd = x.mean(0), np.where(x.std(0) < 1e-8, 1.0, x.std(0))
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3, max_iter=3000, random_state=seed)
    mlp.fit((x - mu) / sd, train_df["Y"].to_numpy(float))
    return mlp.predict((x - mu) / sd), mlp.predict((xt - mu) / sd)


def evaluate_linear_methods(
    train_df: pd.DataFrame, test_df: pd.DataFrame, *,
    residualization_strength: float = 1.0, anchor_rho: float = 10.0,
    include_oracles: bool = True, include_context_scope: bool = True, include_da_baselines: bool = True,
    cross_fit: bool = False, seed: int = 0,
) -> pd.DataFrame:
    """Evaluate all Scope-I (L calibration-only) and Scope-II (L as predictor feature) methods."""
    ntr, nte = add_naive_residual(train_df, test_df)
    str_, ste = add_source_prism_residual(train_df, test_df, strength=residualization_strength)
    catr, cate = add_causality_aware_residual(train_df, test_df)
    ptr, pte = add_prism_residual(train_df, test_df, strength=residualization_strength, cross_fit=cross_fit, seed=seed)
    l_cols = _context_cols(train_df)

    specs: list[tuple[str, str, list[str], pd.DataFrame, pd.DataFrame, str | None, str]] = [
        ("Use-Mixed", "no_L", ["H", "M"], train_df, test_df, None, "ridge"),
        ("Action-Augmented", "no_L", ["H", "M", "A"], train_df, test_df, None, "ridge"),
        ("Drop-Mixed", "no_L", ["H"], train_df, test_df, None, "ridge"),
        ("Anchor-AL", "no_L", ["H", "M"], train_df, test_df, None, "anchor"),
        ("Naive-Residual", "no_L", ["H", "M_naive_res"], ntr, nte, "M_naive_res", "ridge"),
        ("Causality-Aware-Source", "no_L", ["H", "M_ca_res"], catr, cate, "M_ca_res", "ridge"),
        ("Source-PRISM", "no_L", ["H", "M_source_prism_res"], str_, ste, "M_source_prism_res", "ridge"),
        ("PRISM-linear", "no_L", ["H", "M_prism_res"], ptr, pte, "M_prism_res", "ridge"),
    ]
    if include_da_baselines:
        specs.extend([
            ("IW-Ridge", "no_L", ["H", "M"], train_df, test_df, None, "iw"),
            ("CORAL-Ridge", "no_L", ["H", "M"], train_df, test_df, None, "coral"),
            ("CORAL-All", "with_L", ["H", "M", "A"] + l_cols, train_df, test_df, None, "coral"),
            ("IW-All", "with_L", ["H", "M", "A"] + l_cols, train_df, test_df, None, "iw"),
            ("EnvNorm-Ridge", "no_L", ["H", "M"], train_df, test_df, None, "envnorm"),
        ])
    if include_context_scope and l_cols != ["H"]:
        specs.extend([
            ("L-Only", "with_L", l_cols, train_df, test_df, None, "ridge"),
            ("Drop+L", "with_L", ["H"] + l_cols, train_df, test_df, None, "ridge"),
            ("Use-Mixed+L", "with_L", ["H"] + l_cols + ["M"], train_df, test_df, None, "ridge"),
            ("PRISM+L", "with_L", ["H"] + l_cols + ["M_prism_res"], ptr, pte, "M_prism_res", "ridge"),
        ])
    if include_oracles and "S" in train_df.columns and "M_oracle_res" in train_df.columns:
        specs.extend([
            ("Oracle-Residual", "oracle", ["H", "M_oracle_res"], train_df, test_df, "M_oracle_res", "ridge"),
            ("Oracle-S", "oracle", ["S"], train_df, test_df, None, "ridge"),
        ])

    rows: list[dict] = []
    for name, scope, feats, tr, te, rcol, kind in specs:
        if kind == "anchor":
            anc = [c for c in (["A"] + l_cols) if c in tr.columns and c in te.columns]
            tr_p, te_p = fit_predict_anchor(tr, te, feats, anc, rho=anchor_rho)
        elif kind == "iw":
            tr_p, te_p = fit_predict_iw_ridge(tr, te, feats)
        elif kind == "coral":
            tr_p, te_p = fit_predict_coral(tr, te, feats)
        elif kind == "envnorm":
            tr_p, te_p = fit_predict_envnorm(tr, te, feats)
        else:
            tr_p, te_p = fit_predict_ridge(tr, te, feats)
        tr_mse, te_mse = mse(tr["Y"], tr_p), mse(te["Y"], te_p)
        cs = corr(te[rcol], te["S"]) if (rcol and "S" in te.columns) else None
        ca = corr(te[rcol], te["A"]) if rcol else None
        rows.append(MethodResult(name, scope, te_mse, tr_mse, te_mse - tr_mse, cs, ca).__dict__)
    return pd.DataFrame(rows)


def choose_lambda_loeo(train_envs: Iterable[pd.DataFrame], lambdas: Iterable[float]) -> float:
    """Select lambda by leave-one-environment-out validation across m >= 2 labeled source environments."""
    envs = [df.copy() for df in train_envs]
    grid = [float(v) for v in lambdas]
    if len(envs) < 2:
        raise ValueError("LOEO lambda selection requires at least two labeled source environments; default lambda=1.0 otherwise.")
    scores: list[tuple[float, float]] = []
    for lam in grid:
        res_envs = [add_prism_residual(d, d, strength=lam)[0] for d in envs]
        risks = []
        for idx, heldout in enumerate(res_envs):
            pool = pd.concat([d for j, d in enumerate(res_envs) if j != idx], ignore_index=True)
            _, pred = fit_predict_ridge(pool, heldout, ["H", "M_prism_res"])
            risks.append(mse(heldout["Y"], pred))
        scores.append((float(np.mean(risks) + np.std(risks)), lam))
    return min(scores, key=lambda item: (item[0], abs(item[1] - 1.0)))[1]
