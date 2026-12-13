"""Synthetic recommendation SCMs and closed-form population risk expressions."""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LinearRecParams:
    """Parameters for the linear recommendation SCM (default sigma_l=0.5)."""

    n: int = 3000
    sigma_s: float = 1.0
    sigma_h: float = 0.8
    sigma_l: float = 0.5
    sigma_a: float = 0.3
    sigma_m: float = 0.2
    sigma_y: float = 0.2
    alpha: float = 1.0
    beta: float = 1.0
    kappa: float = 1.0
    theta: float = 1.0
    context_scale: float = 1.0
    direct_action_effect: float = 0.0
    seed: int = 0
    env: str = "env"

    def with_updates(self, **kwargs) -> "LinearRecParams":
        return replace(self, **kwargs)


def simulate_environment(params: LinearRecParams) -> pd.DataFrame:
    """Sample one environment from the linear recommendation SCM."""
    rng = np.random.default_rng(params.seed)
    s = rng.normal(0.0, params.sigma_s, size=params.n)
    h = s + rng.normal(0.0, params.sigma_h, size=params.n)
    l = params.context_scale * s + rng.normal(0.0, params.sigma_l, size=params.n)
    a = params.alpha * l + rng.normal(0.0, params.sigma_a, size=params.n)
    m = params.beta * s + params.kappa * a + rng.normal(0.0, params.sigma_m, size=params.n)
    y = params.theta * s + params.direct_action_effect * a + rng.normal(0.0, params.sigma_y, size=params.n)
    return pd.DataFrame({
        "env": params.env, "S": s, "H": h, "L": l, "A": a, "M": m, "Y": y,
        "M_oracle_res": m - params.kappa * a,
    })


def make_train_test(
    *, train: LinearRecParams | None = None, test: LinearRecParams | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tp = train or LinearRecParams(env="source", seed=0)
    ep = test or tp.with_updates(env="target", seed=1, kappa=-1.0)
    return simulate_environment(tp), simulate_environment(ep)


def closed_form_risks(src: LinearRecParams, tgt: LinearRecParams) -> dict[str, float]:
    """Population MSE in target environment tgt for predictors fitted in src (context_scale=1, delta=0)."""
    ss2, sh2, sl2, sa2, sm2, sy2 = (
        src.sigma_s**2, src.sigma_h**2, src.sigma_l**2, src.sigma_a**2, src.sigma_m**2, src.sigma_y**2
    )
    bs, bt = src.beta + src.alpha * src.kappa, tgt.beta + tgt.alpha * tgt.kappa
    eta_s2 = src.kappa**2 * (src.alpha**2 * sl2 + sa2) + sm2
    eta_t2 = tgt.kappa**2 * (tgt.alpha**2 * sl2 + sa2) + sm2
    denom = ss2 * sh2 * bs**2 + eta_s2 * (ss2 + sh2)
    wh = src.theta * ss2 * eta_s2 / denom
    wm = src.theta * ss2 * sh2 * bs / denom
    r_use = (tgt.theta - wh - wm * bt) ** 2 * ss2 + wh**2 * sh2 + wm**2 * eta_t2 + sy2
    inv_s = 1.0 / ss2
    return {
        "Use-Mixed": float(r_use),
        "Drop-Mixed": float(sy2 + tgt.theta**2 / (inv_s + 1.0 / sh2)),
        "L-Only": float(sy2 + tgt.theta**2 / (inv_s + 1.0 / sl2)),
        "Drop+L": float(sy2 + tgt.theta**2 / (inv_s + 1.0 / sh2 + 1.0 / sl2)),
        "PRISM": float(sy2 + tgt.theta**2 / (inv_s + 1.0 / sh2 + tgt.beta**2 / sm2)),
        "PRISM+L": float(sy2 + tgt.theta**2 / (inv_s + 1.0 / sh2 + 1.0 / sl2 + tgt.beta**2 / sm2)),
        "Oracle-S": float(sy2),
    }
