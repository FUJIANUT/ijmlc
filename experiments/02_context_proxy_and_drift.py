"""Experiment 2: policy-context proxy quality (sigma_L) and nonstationary context-state coupling."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from prism.methods import evaluate_linear_methods
from prism.synthetic import LinearRecParams, closed_form_risks, simulate_environment


def main() -> None:
    outdir = ROOT / "results" / "02_context_proxy_and_drift"
    outdir.mkdir(parents=True, exist_ok=True)

    # Part A: Proxy-quality sweep across sigma_L (including old default 0.1 and new default 0.5)
    sigma_ls = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.20, 2.00]
    rows_a, cf_rows = [], []
    for sl in sigma_ls:
        for seed in range(10):
            sp = LinearRecParams(env="source", seed=seed, sigma_l=sl, kappa=1.0)
            tp = sp.with_updates(env="target", seed=20_000 + 100 * seed + int(sl * 100), kappa=-2.0)
            res = evaluate_linear_methods(simulate_environment(sp), simulate_environment(tp), include_da_baselines=False, seed=seed)
            res["seed"], res["sigma_l"] = seed, sl
            rows_a.append(res)
            if seed == 0:
                cf_rows.append({"sigma_l": sl, **closed_form_risks(sp, tp)})

    df_a = pd.concat(rows_a, ignore_index=True)
    df_a.to_csv(outdir / "proxy_quality_raw.csv", index=False)
    df_a.groupby(["sigma_l", "method", "scope"], as_index=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std")
    ).to_csv(outdir / "proxy_quality.csv", index=False)
    pd.DataFrame(cf_rows).to_csv(outdir / "proxy_quality_closed_form.csv", index=False)

    # Part B: Nonstationary context-state coupling L_e = c_e * S + eps_L
    c_targets = [1.0, 0.75, 0.50, 0.25, 0.0, -0.25, -0.50]
    rows_b = []
    for ct in c_targets:
        for seed in range(10):
            sp = LinearRecParams(env="source", seed=seed, sigma_l=0.5, kappa=1.0, context_scale=1.0)
            tp = sp.with_updates(env="target", seed=30_000 + 100 * seed + int((ct + 1) * 100), kappa=-1.0, context_scale=ct)
            res = evaluate_linear_methods(simulate_environment(sp), simulate_environment(tp), include_da_baselines=False, seed=seed)
            res["seed"], res["context_scale_target"] = seed, ct
            rows_b.append(res)

    df_b = pd.concat(rows_b, ignore_index=True)
    df_b.to_csv(outdir / "context_drift_raw.csv", index=False)
    df_b.groupby(["context_scale_target", "method", "scope"], as_index=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std")
    ).to_csv(outdir / "context_drift.csv", index=False)


if __name__ == "__main__":
    main()
