"""Experiment 4: misspecification stress tests (unified noise) and direct action effects on Y."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from prism.metrics import mse
from prism.methods import evaluate_linear_methods, fit_predict_ridge
from prism.residuals import add_prism_residual, compute_split_d1
from prism.synthetic import LinearRecParams, simulate_environment


def _sim_stress(n: int, seed: int, kappa: float, *, nl: float = 0.0, ctx_imp: float = 0.0, lnoise: float = 0.0, unlogged: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.normal(0.0, 1.0, size=n)
    h = s + rng.normal(0.0, 0.8, size=n)
    l_true = s + rng.normal(0.0, 0.5, size=n)
    a = l_true + unlogged * s + rng.normal(0.0, 0.3, size=n)
    imp = kappa * a + nl * (a**2 - float(np.mean(a**2))) + ctx_imp * (0.6 * l_true + 0.4 * (a * l_true - float(np.mean(a * l_true))))
    m = s + imp + rng.normal(0.0, 0.2, size=n)
    y = s + rng.normal(0.0, 0.2, size=n)
    l_obs = l_true + lnoise * rng.normal(0.0, 1.0, size=n)
    return pd.DataFrame({"S": s, "H": h, "L": l_obs, "A": a, "M": m, "Y": y, "M_oracle_res": m - imp})


def main() -> None:
    outdir = ROOT / "results" / "04_boundary_and_direct_effect"
    outdir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("well_specified", "Well-specified", dict()),
        ("quadratic_action", "Quadratic action", dict(nl=0.35)),
        ("context_imprint", "Context-dependent imprint", dict(ctx_imp=0.40)),
        ("noisy_log", "Noisy policy log", dict(lnoise=0.80)),
        ("unlogged_state", "Unlogged state coupling", dict(unlogged=0.45)),
        ("combined_stress", "Combined stress", dict(nl=0.25, ctx_imp=0.25, lnoise=0.50, unlogged=0.80)),
    ]
    rows_m, d1_diag = [], []
    for seed in range(10):
        for idx, (key, label, kw) in enumerate(scenarios):
            tr = _sim_stress(3000, 10_000 + 100 * seed + idx, 1.0, **kw)
            tkw = {**kw}
            if "nl" in tkw:
                tkw["nl"] = -tkw["nl"]
            if "ctx_imp" in tkw:
                tkw["ctx_imp"] = -tkw["ctx_imp"]
            te = _sim_stress(3000, 20_000 + 100 * seed + idx, -1.0, **tkw)
            res = evaluate_linear_methods(tr, te, seed=seed)
            res["seed"], res["scenario"], res["scenario_label"] = seed, key, label
            rows_m.append(res)
            d1 = compute_split_d1(te, strength=1.0, seed=seed)
            d1_diag.append({"seed": seed, "scenario": key, **d1})

    df_m = pd.concat(rows_m, ignore_index=True)
    df_m.to_csv(outdir / "misspecification_raw.csv", index=False)
    df_m.groupby(["scenario", "scenario_label", "method", "scope"], as_index=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std")
    ).to_csv(outdir / "misspecification.csv", index=False)
    pd.DataFrame(d1_diag).groupby("scenario", as_index=False).mean().to_csv(outdir / "misspecification_d1.csv", index=False)

    # Part B: Direct causal action effect Y = S + delta * A + eps_Y
    rows_d = []
    for delta in [0.0, 0.10, 0.25, 0.50, 0.75, 1.00]:
        for seed in range(10):
            sp = LinearRecParams(env="source", seed=seed, sigma_l=0.5, kappa=1.0, direct_action_effect=delta)
            tp = sp.with_updates(env="target", seed=30_000 + 100 * seed + int(delta * 100), kappa=-1.0)
            tr, te = simulate_environment(sp), simulate_environment(tp)
            ptr, pte = add_prism_residual(tr, te)
            specs = [
                ("Use-Mixed", ["H", "M"], tr, te),
                ("Drop-Mixed", ["H"], tr, te),
                ("Action-Augmented", ["H", "M", "A"], tr, te),
                ("Drop+L", ["H", "L"], tr, te),
                ("PRISM-linear", ["H", "M_prism_res"], ptr, pte),
                ("PRISM+A", ["H", "M_prism_res", "A"], ptr, pte),
                ("PRISM+L", ["H", "L", "M_prism_res"], ptr, pte),
                ("PRISM+L+A", ["H", "L", "M_prism_res", "A"], ptr, pte),
            ]
            for nm, feats, a, b in specs:
                _, pr = fit_predict_ridge(a, b, feats)
                rows_d.append({"seed": seed, "delta": delta, "method": nm, "target_mse": mse(b["Y"], pr)})
    df_d = pd.DataFrame(rows_d)
    df_d.to_csv(outdir / "direct_action_effect_raw.csv", index=False)
    df_d.groupby(["delta", "method"], as_index=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std")
    ).to_csv(outdir / "direct_action_effect.csv", index=False)


if __name__ == "__main__":
    main()
