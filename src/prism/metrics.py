"""Evaluation metrics and diagnostic correlations for PRISM."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean((yt - yp) ** 2))


def corr(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def partial_corr(
    x: np.ndarray | pd.Series,
    a: np.ndarray | pd.Series,
    controls: np.ndarray | pd.DataFrame | pd.Series,
) -> float:
    """Sample partial correlation between x and a given linear controls."""
    xv = np.asarray(x, dtype=float)
    av = np.asarray(a, dtype=float)
    cv = np.asarray(controls, dtype=float)
    if cv.ndim == 1:
        cv = cv[:, None]
    z = np.column_stack([np.ones(len(xv)), cv])
    rx = xv - z @ np.linalg.lstsq(z, xv, rcond=None)[0]
    ra = av - z @ np.linalg.lstsq(z, av, rcond=None)[0]
    return corr(rx, ra)
