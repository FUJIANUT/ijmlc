"""Experiment 3: regime map, target calibration sample size, cross-fitting, LOEO lambda, and split D1."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from prism.metrics import mse
from prism.methods import choose_lambda_loeo, evaluate_linear_methods, fit_predict_ridge
from prism.residuals import _fit_action_coef, add_prism_residual, compute_split_d1
from prism.synthetic import LinearRecParams, simulate_environment


def main() -> None:
    outdir = ROOT / "results" / "03_regime_calibration_tuning"
    outdir.mkdir(parents=True, exist_ok=True)

    # A. Regime map (beta x kappa, 10 seeds, sigma_L=0.5)
    reg_rows = []
    for beta in [0.0, 0.25, 0.5, 1.0, 2.0]:
        for kappa in [0.0, 0.25, 0.5, 1.0, 2.0]:
            for seed in range(10):
                sp = LinearRecParams(env="source", seed=seed, beta=beta, kappa=kappa, sigma_l=0.5)
                tp = sp.with_updates(env="target", seed=4000 + seed, kappa=-kappa)
                res = evaluate_linear_methods(simulate_environment(sp), simulate_environment(tp), include_oracles=False, include_da_baselines=False)
                vals = dict(zip(res["method"], res["target_mse"]))
                best_no_l = min(vals["Use-Mixed"], vals["Drop-Mixed"])
                best_with_l = min(vals["Use-Mixed+L"], vals["Drop+L"])
                reg_rows.append({
                    "seed": seed, "beta": beta, "kappa": kappa,
                    "use_mixed": vals["Use-Mixed"], "drop_mixed": vals["Drop-Mixed"], "drop_l": vals["Drop+L"],
                    "prism": vals["PRISM-linear"], "prism_l": vals["PRISM+L"],
                    "gain_no_l": best_no_l - vals["PRISM-linear"], "gain_with_l": best_with_l - vals["PRISM+L"],
                })
    pd.DataFrame(reg_rows).groupby(["beta", "kappa"], as_index=False).mean().to_csv(outdir / "regime_map.csv", index=False)

    # B. Target calibration learning curve across exploration scales sigma_A (50 reps)
    cal_rows = []
    for sa in [0.15, 0.30, 0.60]:
        sp = LinearRecParams(env="source", seed=0, sigma_l=0.5, sigma_a=sa, kappa=1.0)
        tr_r = add_prism_residual(simulate_environment(sp), simulate_environment(sp))[0]
        eval_te = simulate_environment(sp.with_updates(env="target", seed=999, kappa=-2.0, n=20_000))
        drop_mse = mse(eval_te["Y"], fit_predict_ridge(tr_r, eval_te, ["H", "L"])[1])
        v_sl = (sp.sigma_s**2 * sp.sigma_l**2) / (sp.sigma_s**2 + sp.sigma_l**2)
        sig_u2 = sp.beta**2 * v_sl + sp.sigma_m**2
        for ncal in [10, 20, 35, 50, 100, 200, 500, 1000, 3000]:
            errs, tau_errs = [], []
            for rep in range(50):
                cal = simulate_environment(sp.with_updates(env="target", seed=50_000 + 100 * rep + int(sa * 100), kappa=-2.0, n=ncal))
                tau_t = _fit_action_coef(cal, ["L"])
                te_c = eval_te.copy()
                te_c["M_prism_res"] = te_c["M"] - tau_t * te_c["A"]
                _, pred = fit_predict_ridge(tr_r, te_c, ["H", "M_prism_res"])
                errs.append(mse(te_c["Y"], pred))
                tau_errs.append((tau_t - (-2.0)) ** 2)
            cal_rows.append({
                "sigma_a": sa, "drop_l": drop_mse, "n_cal": ncal, "mse_mean": float(np.mean(errs)), "mse_p90": float(np.quantile(errs, 0.9)),
                "emp_tau_mse": float(np.mean(tau_errs)), "theory_tau_mse": float(sig_u2 / ((ncal - 4) * sa**2)),
            })
    pd.DataFrame(cal_rows).to_csv(outdir / "calibration_curve_synthetic.csv", index=False)

    # Compare the discarded marginal-decorrelation rule on the original SCM.
    checks = []
    grid_old = np.round(np.arange(0.0, 3.01, 0.01), 2)
    for seed in range(10):
        sp = LinearRecParams(seed=seed, sigma_l=0.10)
        tr = simulate_environment(sp)
        te = simulate_environment(sp.with_updates(seed=30_000 + seed, kappa=-1.0))
        tau = _fit_action_coef(tr, ["L"])
        selected = min(grid_old, key=lambda g: abs(np.corrcoef(tr["M"]-g*tau*tr["A"], tr["A"])[0,1]))
        record = {"seed": seed, "selected": selected}
        for label, g in (("fixed", 1.0), ("marginal", selected)):
            a, b = add_prism_residual(tr, te, strength=g)
            record[label] = mse(b["Y"], fit_predict_ridge(a, b, ["H", "M_prism_res"])[1])
        checks.append(record)
    pd.DataFrame(checks).to_csv(outdir / "marginal_check.csv", index=False)

    # C. Cross-fitting vs same-sample + lambda sweep + LOEO validation + split D1
    cf_rows, lam_rows, d1_rows = [], [], []
    for n in [50, 100, 300, 1000, 3000]:
        for rep in range(30):
            sp = LinearRecParams(env="source", seed=60_000 + rep, n=n, sigma_l=0.5, kappa=1.0)
            tp = sp.with_updates(env="target", seed=70_000 + rep, kappa=-2.0)
            tr, te = simulate_environment(sp), simulate_environment(tp)
            for cfit in (False, True):
                ptr, pte = add_prism_residual(tr, te, cross_fit=cfit, seed=rep)
                _, pr = fit_predict_ridge(ptr, pte, ["H", "M_prism_res"])
                cf_rows.append({"n": n, "rep": rep, "cross_fit": cfit, "target_mse": mse(te["Y"], pr)})
    pd.DataFrame(cf_rows).groupby(["n", "cross_fit"], as_index=False).agg(mse_mean=("target_mse", "mean"), mse_std=("target_mse", "std")).to_csv(
        outdir / "crossfit_comparison.csv", index=False
    )

    for seed in range(10):
        tr, te = simulate_environment(LinearRecParams(seed=seed, sigma_l=0.5)), simulate_environment(LinearRecParams(seed=1000 + seed, sigma_l=0.5, kappa=-1.0))
        for lam in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
            ptr, pte = add_prism_residual(tr, te, strength=lam)
            _, pr = fit_predict_ridge(ptr, pte, ["H", "M_prism_res"])
            d1 = compute_split_d1(te, strength=lam, seed=seed)
            lam_rows.append({"seed": seed, "lambda": lam, "target_mse": mse(te["Y"], pr), **d1})
    pd.DataFrame(lam_rows).groupby("lambda", as_index=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std"),
        heldout_d1_mean=("heldout_d1", "mean"), insample_d1_mean=("insample_d1", "mean"),
    ).to_csv(outdir / "lambda_and_d1.csv", index=False)

    grid = np.round(np.arange(0.0, 1.81, 0.1), 2)
    loeo_rows = []
    for scen, lnoise, nl in [("well_specified", 0.0, 0.0), ("noisy_log", 0.8, 0.0), ("quadratic_imprint", 0.0, 0.25)]:
        for seed in range(10):
            rng = np.random.default_rng(8000 + seed)
            srcs, te = [], None
            for idx, kap in enumerate([0.4, 1.0, 1.6, -1.0]):
                d = simulate_environment(LinearRecParams(seed=9000 + 20 * seed + idx, sigma_l=0.5, kappa=kap))
                if nl != 0.0:
                    sgn = -1.0 if idx == 3 else 1.0
                    d["M"] = d["M"] + sgn * nl * (d["A"] ** 2 - d["A"].pow(2).mean())
                if lnoise > 0.0:
                    d["L"] = d["L"] + lnoise * rng.normal(size=len(d))
                if idx < 3:
                    srcs.append(d)
                else:
                    te = d
            lam_hat = choose_lambda_loeo(srcs, grid)
            curve = {}
            for g in grid:
                ps = pd.concat([add_prism_residual(s, s, strength=float(g))[0] for s in srcs], ignore_index=True)
                pt = add_prism_residual(te, te, strength=float(g))[0]
                _, pr = fit_predict_ridge(ps, pt, ["H", "M_prism_res"])
                curve[float(g)] = mse(te["Y"], pr)
            opt_g = min(curve, key=curve.get)
            loeo_rows.append({
                "scenario": scen, "seed": seed, "loeo_lambda": lam_hat, "opt_lambda": opt_g,
                "mse_loeo": curve[lam_hat], "mse_lambda1": curve[1.0], "mse_opt": curve[opt_g],
            })
    pd.DataFrame(loeo_rows).groupby("scenario", as_index=False).mean().to_csv(outdir / "loeo_validation.csv", index=False)


if __name__ == "__main__":
    main()
