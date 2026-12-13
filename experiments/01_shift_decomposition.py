"""Experiment 1: separate exposure-policy (alpha), imprint (kappa), and joint shifts."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from prism.baselines import fit_predict_multisource
from prism.metrics import mse
from prism.methods import evaluate_linear_methods, fit_predict_ridge
from prism.residuals import add_prism_residual
from prism.synthetic import LinearRecParams, closed_form_risks, simulate_environment


def main() -> None:
    outdir = ROOT / "results" / "01_shift_decomposition"
    outdir.mkdir(parents=True, exist_ok=True)

    rows, theory_rows = [], []
    alpha_grid = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]
    kappa_grid = [1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0]
    joint_grid = [(1.0, 1.0), (0.5, 0.5), (0.0, 0.0), (-0.5, -0.5), (-1.0, -1.0), (-1.5, -1.5), (-2.0, -2.0), (2.5, -2.0)]

    for seed in range(10):
        src_p = LinearRecParams(env="source", seed=seed, alpha=1.0, kappa=1.0, sigma_l=0.5)
        tr = simulate_environment(src_p)
        sweeps = (
            [("alpha_only", a, 1.0) for a in alpha_grid]
            + [("kappa_only", 1.0, k) for k in kappa_grid]
            + [("joint", a, k) for a, k in joint_grid]
        )
        for idx, (regime, a_t, k_t) in enumerate(sweeps):
            tgt_p = src_p.with_updates(env="target", seed=10_000 + 200 * seed + idx, alpha=a_t, kappa=k_t)
            te = simulate_environment(tgt_p)
            res = evaluate_linear_methods(tr, te, seed=seed)
            res["seed"], res["regime"], res["alpha_target"], res["kappa_target"] = seed, regime, a_t, k_t
            rows.append(res)
            if seed == 0:
                cf = closed_form_risks(src_p, tgt_p)
                theory_rows.append({"regime": regime, "alpha_target": a_t, "kappa_target": k_t, **cf})

    raw = pd.concat(rows, ignore_index=True)
    raw.to_csv(outdir / "shift_decomposition_raw.csv", index=False)
    summary = raw.groupby(["regime", "alpha_target", "kappa_target", "method", "scope"], as_index=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std"),
    )
    summary.to_csv(outdir / "shift_decomposition.csv", index=False)
    pd.DataFrame(theory_rows).to_csv(outdir / "shift_closed_form.csv", index=False)

    # Multi-source invariant-learning comparison (m=3 source environments)
    ms_rows = []
    for seed in range(10):
        srcs = [
            simulate_environment(LinearRecParams(env=f"s{i}", seed=500 * seed + i, alpha=a, kappa=k, sigma_l=0.5))
            for i, (a, k) in enumerate([(0.7, 0.5), (1.0, 1.0), (1.3, 1.5)])
        ]
        te = simulate_environment(LinearRecParams(env="target", seed=80_000 + seed, alpha=-1.0, kappa=-2.0, sigma_l=0.5))
        pool = pd.concat(srcs, ignore_index=True)
        _, p_pool = fit_predict_ridge(pool, te, ["H", "M"])
        ms_rows.append({"seed": seed, "method": "Pooled-Use-Mixed", "target_mse": mse(te["Y"], p_pool)})
        for kind, name in [("irm", "IRM"), ("vrex", "V-REx"), ("groupdro", "GroupDRO")]:
            ms_rows.append({"seed": seed, "method": name, "target_mse": mse(te["Y"], fit_predict_multisource(srcs, te, ["H", "M"], kind))})
        p_srcs = [add_prism_residual(d, d)[0] for d in srcs]
        p_te = add_prism_residual(te, te)[0]
        for feats, nm in [(["H", "M_prism_res"], "PRISM"), (["H", "L", "M_prism_res"], "PRISM+L"), (["H", "L"], "Drop+L")]:
            _, pr = fit_predict_ridge(pd.concat(p_srcs, ignore_index=True), p_te, feats)
            ms_rows.append({"seed": seed, "method": nm, "target_mse": mse(te["Y"], pr)})
    ms_df = pd.DataFrame(ms_rows)
    ms_df.to_csv(outdir / "multisource_raw.csv", index=False)
    ms_df.groupby("method", as_index=False).agg(target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std")).to_csv(
        outdir / "multisource_summary.csv", index=False
    )


if __name__ == "__main__":
    main()
