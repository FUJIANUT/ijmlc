"""Experiment 7: Exploratory natural-variable observational study on KuaiRand-Pure."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from prism.baselines import fit_predict_coral, fit_predict_iw_ridge, fit_predict_envnorm
from prism.datasets import ensure_kuairand
from prism.metrics import mse
from prism.methods import fit_predict_ridge
from prism.residuals import add_prism_residual, add_source_prism_residual


def _build_cohort(all_logs: pd.DataFrame, rnd_logs: pd.DataFrame, hist_u: pd.DataFrame, obs_lo: int, obs_hi: int, y_lo: int, y_hi: int, min_n: int = 20, min_y: int = 8) -> pd.DataFrame:
    w = all_logs[(all_logs["date"] >= obs_lo) & (all_logs["date"] <= obs_hi)].copy()
    w["is_tab1"] = (w["tab"] == 1).astype(float)
    g = w.groupby("user_id").agg(
        n_obs=("is_click", "size"), M=("is_click", "mean"),
        A=("is_rand", lambda s: 1.0 - float(s.mean())), tab1_share=("is_tab1", "mean"),
    )
    yw = rnd_logs[(rnd_logs["date"] >= y_lo) & (rnd_logs["date"] <= y_hi)]
    y = yw.groupby("user_id").agg(Y=("is_click", "mean"), n_y=("is_click", "size"))
    d = g.join(hist_u, how="inner").join(y, how="inner")
    d = d[(d["n_obs"] >= min_n) & (d["n_y"] >= min_y) & (d["h_n"] >= 20)].copy().reset_index()
    d["L_vol"] = np.log(d["n_obs"].to_numpy(float))
    d["L_tab"] = d["tab1_share"].to_numpy(float)
    return d


def _imprint_coef_se(df: pd.DataFrame) -> tuple[float, float]:
    x = np.column_stack([np.ones(len(df)), df["L_vol"], df["L_tab"], df["A"]])
    beta = np.linalg.lstsq(x, df["M"].to_numpy(float), rcond=None)[0]
    res = df["M"].to_numpy(float) - x @ beta
    cov = float(res.var(ddof=4)) * np.linalg.pinv(x.T @ x)
    return float(beta[-1]), float(np.sqrt(max(cov[-1, -1], 0.0)))


def slope_contrast(src: pd.DataFrame, tgt: pd.DataFrame) -> dict:
    """User-clustered sandwich SE for the difference of two OLS slopes (CR0).

    Each user's influence adds across windows before squaring. The same
    calculation works for disjoint cohorts. No user identifiers are exported.
    """
    def influence(df):
        x = np.column_stack([np.ones(len(df)), df["L_vol"], df["L_tab"], df["A"]])
        y = df["M"].to_numpy(float)
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        psi = (x @ np.linalg.pinv(x.T @ x)[:, -1]) * (y - x @ beta)
        return float(beta[-1]), pd.Series(psi, index=df["user_id"]).groupby(level=0).sum()

    bs, ps = influence(src)
    bt, pt = influence(tgt)
    diff = bt - bs
    se = float(np.linalg.norm(pt.subtract(ps, fill_value=0.0)))
    return {"n_shared": len(ps.index.intersection(pt.index)), "slope_delta": diff,
            "se_delta_cluster": se, "z_cluster": abs(diff)/se if se > 0 else np.nan,
            "delta_lo": diff - 1.96*se, "delta_hi": diff + 1.96*se}


def _eval_split(src: pd.DataFrame, tgt: pd.DataFrame, *, n_boot: int = 1000, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    ptr, pte = add_prism_residual(src, tgt)
    str_, ste = add_source_prism_residual(src, tgt)
    preds: dict[str, np.ndarray] = {}
    for nm, feats, a, b in [
        ("Drop-Mixed", ["H"], src, tgt),
        ("Use-Mixed", ["H", "M"], src, tgt),
        ("Action-Augmented", ["H", "M", "A"], src, tgt),
        ("L-Only", ["L_vol", "L_tab"], src, tgt),
        ("Use-Mixed+L", ["H", "L_vol", "L_tab", "M"], src, tgt),
        ("Drop+L", ["H", "L_vol", "L_tab"], src, tgt),
        ("Source-PRISM", ["H", "M_source_prism_res"], str_, ste),
        ("PRISM-linear", ["H", "M_prism_res"], ptr, pte),
        ("PRISM+L", ["H", "L_vol", "L_tab", "M_prism_res"], ptr, pte),
    ]:
        _, preds[nm] = fit_predict_ridge(a, b, feats, ridge=1e-3)
    _, preds["IW-Ridge"] = fit_predict_iw_ridge(src, tgt, ["H", "M"])
    _, preds["CORAL-Ridge"] = fit_predict_coral(src, tgt, ["H", "M"])
    _, preds["EnvNorm-Ridge"] = fit_predict_envnorm(src, tgt, ["H", "M"])
    logs = ["H", "M", "A", "L_vol", "L_tab"]
    _, preds["CORAL-All"] = fit_predict_coral(src, tgt, logs)
    _, preds["IW-All"] = fit_predict_iw_ridge(src, tgt, logs)
    # Target-oracle reference (2-fold within target using target Y)
    p_ora = np.empty(len(tgt))
    p_ora[1::2] = fit_predict_ridge(tgt.iloc[::2], tgt.iloc[1::2], ["H", "M"], ridge=1e-3)[1]
    p_ora[::2] = fit_predict_ridge(tgt.iloc[1::2], tgt.iloc[::2], ["H", "M"], ridge=1e-3)[1]
    preds["Target-Trained-Ref"] = p_ora

    yt = tgt["Y"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx_boot = rng.integers(0, len(yt), size=(n_boot, len(yt)))
    rows = []
    sq_use = (yt - preds["Use-Mixed"]) ** 2
    for nm, pr in preds.items():
        sq = (yt - pr) ** 2
        boots = sq[idx_boot].mean(axis=1)
        diff_boots = (sq_use[idx_boot] - sq[idx_boot]).mean(axis=1)
        rows.append({
            "method": nm, "target_mse": mse(yt, pr),
            "ci_lo": float(np.quantile(boots, 0.025)), "ci_hi": float(np.quantile(boots, 0.975)),
            "gain_vs_use": float(sq_use.mean() - sq.mean()),
            "gain_ci_lo": float(np.quantile(diff_boots, 0.025)), "gain_ci_hi": float(np.quantile(diff_boots, 0.975)),
        })
    ts, ses = _imprint_coef_se(src)
    tt, set_ = _imprint_coef_se(tgt)
    meta = {"n_src": len(src), "n_tgt": len(tgt), "A_src": float(src["A"].mean()), "A_tgt": float(tgt["A"].mean()),
            "A_tgt_sd": float(tgt["A"].std()), "tau_src": ts, "se_src": ses, "tau_tgt": tt, "se_tgt": set_}
    meta.update(slope_contrast(src, tgt))
    return pd.DataFrame(rows), meta


def main() -> None:
    data_root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
    outdir = ROOT / "results" / "07_kuairand_observational"
    outdir.mkdir(parents=True, exist_ok=True)
    raw = ensure_kuairand(data_root)
    cols = ["user_id", "date", "is_click", "is_rand", "tab"]
    hist = pd.read_csv(raw / "log_standard_4_08_to_4_21_pure.csv", usecols=cols)
    std = pd.read_csv(raw / "log_standard_4_22_to_5_08_pure.csv", usecols=cols)
    rnd = pd.read_csv(raw / "log_random_4_22_to_5_08_pure.csv", usecols=cols)
    allx = pd.concat([std, rnd], ignore_index=True)
    allx.groupby("date", as_index=False).agg(n=("is_click", "size"), personalized_share=("is_rand", lambda s: 1.0 - float(s.mean())), ctr=("is_click", "mean")).to_csv(
        outdir / "daily_policy_mix.csv", index=False
    )
    hist_u = hist.groupby("user_id").agg(H=("is_click", "mean"), h_n=("is_click", "size"))

    res_all, meta_all = [], []
    # Split 1 (Temporal platform policy-mix drop after May 3): Apr 22-27 (Y: Apr 28-May 2) -> May 3-5 (Y: May 6-8)
    for min_n in [15, 20, 30]:
        s_t = _build_cohort(allx, rnd, hist_u, 20220422, 20220427, 20220428, 20220502, min_n=min_n, min_y=6)
        t_t = _build_cohort(allx, rnd, hist_u, 20220503, 20220505, 20220506, 20220508, min_n=min_n, min_y=6)
        r_df, m_d = _eval_split(s_t, t_t)
        r_df["design"], r_df["min_n"] = "temporal_shift", min_n
        res_all.append(r_df)
        meta_all.append({"design": "temporal_shift", "min_n": min_n, **m_d})

    # Split 2 (Exposure-share regime contrast): Apr 22-30 high (>=60th pct) vs low (<=40th pct) personalized share, Y: May 1-8 random CTR
    for min_n in [15, 20, 30]:
        full = _build_cohort(allx, rnd, hist_u, 20220422, 20220430, 20220501, 20220508, min_n=min_n, min_y=10)
        if min_n == 20:
            slope, se = _imprint_coef_se(full)
            pd.DataFrame([{"n_users": len(full), "tau": slope, "se_ols": se}]).to_csv(
                outdir / "full_window_slope.csv", index=False)
        q40, q60 = full["A"].quantile([0.4, 0.6])
        r_df, m_d = _eval_split(full[full["A"] >= q60].copy(), full[full["A"] <= q40].copy())
        r_df["design"], r_df["min_n"] = "exposure_regime_split", min_n
        res_all.append(r_df)
        meta_all.append({"design": "exposure_regime_split", "min_n": min_n, **m_d})

    pd.concat(res_all, ignore_index=True).to_csv(outdir / "observational_results.csv", index=False)
    pd.DataFrame(meta_all).to_csv(outdir / "observational_metadata.csv", index=False)


if __name__ == "__main__":
    main()
