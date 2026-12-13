"""Experiment 5: MovieLens and KuaiRand semi-synthetic benchmarks, calibration curves, and anchor sweep."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from prism.baselines import fit_predict_anchor
from prism.datasets import _slogit, _z, load_kuairand_tables, make_movielens_semisynthetic
from prism.metrics import mse
from prism.methods import evaluate_linear_methods, fit_predict_ridge
from prism.residuals import _fit_action_coef, add_prism_residual
from prism.synthetic import LinearRecParams, simulate_environment


def _kuairand_env(logs: pd.DataFrame, env: str, kap: float, seed: int, tables: tuple, *, natural_l: bool = False, n: int = 80_000) -> pd.DataFrame:
    _, _, _, upref, uhist, vtab, prior = tables
    rng = np.random.default_rng(seed)
    out = logs.sample(n=min(n, len(logs)), random_state=seed).merge(upref, on="user_id", how="left")
    out = out.merge(uhist, on="user_id", how="left").merge(vtab, on="video_id", how="left").fillna(0.0)
    up = _slogit(out["u_long"].to_numpy(float), out["u_n"].to_numpy(float), prior)
    vp = _slogit(out["v_long"].to_numpy(float), out["v_n"].to_numpy(float), prior)
    pf = np.clip(out["play_time_ms"].to_numpy(float) / np.maximum(out["duration_ms"].to_numpy(float), 1.0), 0.0, 3.0)
    s = _z(0.40 * up + 0.40 * vp + 0.20 * _z(np.log1p(pf)))
    h = _z(0.70 * out["h_long"].to_numpy(float) + 0.20 * out["h_click"].to_numpy(float) + 0.10 * np.log1p(out["h_n"].to_numpy(float)) + 0.45 * rng.normal(size=len(out)))
    if natural_l:
        l = _z(0.40 * _z(out["h_long"]) + 0.30 * _z(out["v_prior_logit"]) + 0.15 * _z(out["tab"]) + 0.15 * _z(out["video_duration"]))
    else:
        l = _z(0.60 * s + 0.25 * out["tab"].to_numpy(float) + 0.15 * _z(out["video_duration"]) + 0.05 * rng.normal(size=len(out)))
    a = _z(out["p_score"].to_numpy(float) + 0.60 * l + 0.15 * rng.normal(size=len(out)))
    m = s + kap * a + rng.normal(0.0, 0.35, len(out))
    y = s + rng.normal(0.0, 0.35, len(out))
    return pd.DataFrame({"env": env, "S": s, "H": h, "L": l, "A": a, "M": m, "Y": y, "M_oracle_res": m - kap * a})


def main() -> None:
    data_root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
    outdir = ROOT / "results" / "05_semisynthetic_benchmarks"
    outdir.mkdir(parents=True, exist_ok=True)
    ktables = load_kuairand_tables(data_root)
    _, k_src, k_tgt, *_ = ktables

    ml_rows, kr_rows, cal_rows, anc_rows = [], [], [], []
    for seed in range(10):
        ml_tr, ml_te = make_movielens_semisynthetic(data_root, seed=seed)
        r_ml = evaluate_linear_methods(ml_tr, ml_te, seed=seed)
        r_ml["seed"] = seed
        ml_rows.append(r_ml)

        for nat_flag, variant in [(False, "state_augmented_L"), (True, "natural_logged_L")]:
            for kap in ([-1.0, -0.5, 0.0, 0.5, 1.0] if not nat_flag else [-1.0]):
                ktr = _kuairand_env(k_src, "standard", 1.0, 1000 + seed, ktables, natural_l=nat_flag)
                kte = _kuairand_env(k_tgt, "random", kap, 2000 + seed, ktables, natural_l=nat_flag)
                r_kr = evaluate_linear_methods(ktr, kte, seed=seed)
                r_kr["seed"], r_kr["variant"], r_kr["target_kappa"] = seed, variant, kap
                kr_rows.append(r_kr)

        # Anchor strength rho sweep across Synthetic (kappa_t=-2) and MovieLens (kappa_t=-1)
        syn_tr = simulate_environment(LinearRecParams(seed=seed, sigma_l=0.5, kappa=1.0))
        syn_te = simulate_environment(LinearRecParams(seed=1000 + seed, sigma_l=0.5, kappa=-2.0))
        for dname, dtr, dte in [("Synthetic (shift=3.0)", syn_tr, syn_te), ("MovieLens", ml_tr, ml_te)]:
            for rho in [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
                _, pr = fit_predict_anchor(dtr, dte, ["H", "M"], ["A", "L"], rho=rho)
                anc_rows.append({"dataset": dname, "seed": seed, "rho": rho, "anchor_mse": mse(dte["Y"], pr)})

    # Semi-synthetic target calibration sample-size curves (30 reps)
    ml_tr0, ml_te0 = make_movielens_semisynthetic(data_root, seed=0)
    kr_tr0 = _kuairand_env(k_src, "standard", 1.0, 1000, ktables, natural_l=True)
    kr_te0 = _kuairand_env(k_tgt, "random", -1.0, 2000, ktables, natural_l=True)
    for dname, dtr, dte in [("MovieLens", ml_tr0, ml_te0), ("KuaiRand", kr_tr0, kr_te0)]:
        ptr0 = add_prism_residual(dtr, dtr)[0]
        # Disjoint interaction sets within a fixed transductive covariate pool.
        split = np.random.default_rng(602).permutation(len(dte))
        pool, holdout = dte.iloc[split[:len(dte)//2]], dte.iloc[split[len(dte)//2:]]
        assert pool.index.intersection(holdout.index).empty
        for ncal in [15, 30, 50, 100, 250, 500, 1000, 3000]:
            errs = []
            for rep in range(30):
                sub = pool.sample(n=ncal, random_state=7000 + rep)
                tau_t = _fit_action_coef(sub, ["L"])
                tec = holdout.copy()
                tec["M_prism_res"] = tec["M"] - tau_t * tec["A"]
                _, pr = fit_predict_ridge(ptr0, tec, ["H", "M_prism_res"])
                errs.append(mse(tec["Y"], pr))
            cal_rows.append({"dataset": dname, "n_cal": ncal, "mse_mean": float(np.mean(errs)), "mse_p90": float(np.quantile(errs, 0.9))})

    pd.concat(ml_rows, ignore_index=True).groupby(["method", "scope"], as_index=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std")
    ).to_csv(outdir / "movielens_summary.csv", index=False)
    pd.concat(kr_rows, ignore_index=True).groupby(["variant", "target_kappa", "method", "scope"], as_index=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std")
    ).to_csv(outdir / "kuairand_summary.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(outdir / "semisynthetic_calibration.csv", index=False)
    pd.DataFrame(anc_rows).groupby(["dataset", "rho"], as_index=False).agg(
        anchor_mse_mean=("anchor_mse", "mean"), anchor_mse_std=("anchor_mse", "std")
    ).to_csv(outdir / "anchor_rho_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
