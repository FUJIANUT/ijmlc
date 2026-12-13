"""Smoke tests for the PRISM R1 reproducibility package."""

from __future__ import annotations

import pytest
from prism.methods import choose_lambda_loeo, evaluate_linear_methods
from prism.residuals import compute_split_d1
from prism.synthetic import LinearRecParams, closed_form_risks, make_train_test, simulate_environment


def test_default_shift_and_closed_form() -> None:
    src_p = LinearRecParams(env="source", seed=0, sigma_l=0.5, kappa=1.0)
    tgt_p = src_p.with_updates(env="target", seed=1, kappa=-2.0)
    tr, te = simulate_environment(src_p.with_updates(n=6000)), simulate_environment(tgt_p.with_updates(n=6000))
    res = dict(zip(evaluate_linear_methods(tr, te)["method"], evaluate_linear_methods(tr, te)["target_mse"]))
    cf = closed_form_risks(src_p, tgt_p)
    assert res["PRISM-linear"] < res["L-Only"] < res["Drop-Mixed"] < res["Use-Mixed"]
    assert abs(res["PRISM-linear"] - cf["PRISM"]) < 0.015
    assert abs(res["L-Only"] - cf["L-Only"]) < 0.02


def test_alpha_only_vs_kappa_shift() -> None:
    src = simulate_environment(LinearRecParams(env="source", seed=2, alpha=1.0, kappa=1.0))
    tgt_alpha = simulate_environment(LinearRecParams(env="target", seed=3, alpha=-1.5, kappa=1.0))
    res_a = dict(zip(evaluate_linear_methods(src, tgt_alpha)["method"], evaluate_linear_methods(src, tgt_alpha)["target_mse"]))
    assert abs(res_a["Source-PRISM"] - res_a["PRISM-linear"]) < 0.005
    assert res_a["PRISM-linear"] < res_a["Causality-Aware-Source"] < res_a["Use-Mixed"]


def test_split_d1_and_loeo_guard() -> None:
    _, te = make_train_test()
    d1 = compute_split_d1(te, strength=1.0, seed=0)
    assert d1["insample_d1"] < 1e-12
    assert d1["heldout_d1"] < d1["raw_target_pcorr"]
    with pytest.raises(ValueError):
        choose_lambda_loeo([te], [0.5, 1.0])


def test_original_precision_and_equal_access():
    src = LinearRecParams(seed=0, sigma_l=0.1)
    tgt = src.with_updates(seed=1, kappa=-2.0)
    risks = closed_form_risks(src, tgt)
    assert risks["Use-Mixed"] == pytest.approx(2.118574942086914)
    assert risks["PRISM+L"] < risks["Drop+L"] < risks["L-Only"] < risks["PRISM"]
    result = evaluate_linear_methods(simulate_environment(src), simulate_environment(tgt))
    assert {"IW-All", "CORAL-All"}.issubset(set(result.method))


def test_shared_user_variance():
    from pathlib import Path
    from runpy import run_path
    import numpy as np
    check = run_path(str(Path(__file__).resolve().parents[1] / "experiments" / "07_kuairand_observational_case.py"))["slope_contrast"]
    df = simulate_environment(LinearRecParams(n=50)).rename(columns={"L":"L_vol","H":"L_tab"})
    df["user_id"] = np.arange(len(df))
    same = check(df, df)
    disjoint = check(df, df.assign(user_id=df.user_id + 50))
    assert same["n_shared"] == 50 and same["se_delta_cluster"] == pytest.approx(0.0)
    assert disjoint["n_shared"] == 0 and disjoint["se_delta_cluster"] > 0
