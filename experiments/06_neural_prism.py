"""Experiment 6: Neural PRISM predictor under nonlinear stable outcomes (sigma_L=0.5)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from prism.metrics import mse
from prism.methods import fit_predict_mlp, fit_predict_ridge
from prism.residuals import add_prism_residual


def _sim_nonlinear_y(n: int, seed: int, kappa: float, curvature: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.normal(0.0, 1.0, size=n)
    h = s + rng.normal(0.0, 0.8, size=n)
    l = s + rng.normal(0.0, 0.5, size=n)
    a = l + rng.normal(0.0, 0.3, size=n)
    m = s + kappa * a + rng.normal(0.0, 0.2, size=n)
    y = s + curvature * (s**2 - 1.0) + rng.normal(0.0, 0.2, size=n)
    return pd.DataFrame({"S": s, "H": h, "L": l, "A": a, "M": m, "Y": y, "M_oracle_res": m - kappa * a})


def main() -> None:
    outdir = ROOT / "results" / "06_neural_prism"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(10):
        for idx, c in enumerate([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]):
            tr = _sim_nonlinear_y(3000, 30_000 + 100 * seed + idx, 1.0, c)
            te = _sim_nonlinear_y(3000, 40_000 + 100 * seed + idx, -1.0, c)
            ptr, pte = add_prism_residual(tr, te)
            specs = [
                ("Use-Mixed", ["H", "M"], tr, te),
                ("Drop-Mixed", ["H"], tr, te),
                ("Drop+L", ["H", "L"], tr, te),
                ("PRISM", ["H", "M_prism_res"], ptr, pte),
                ("PRISM+L", ["H", "L", "M_prism_res"], ptr, pte),
                ("Oracle-Residual", ["H", "M_oracle_res"], tr, te),
            ]
            for nm, feats, a, b in specs:
                for pred_kind, fn in [("ridge", fit_predict_ridge), ("mlp", lambda x, y, f: fit_predict_mlp(x, y, f, seed=seed))]:
                    _, pr = fn(a, b, feats)
                    rows.append({"seed": seed, "nonlinearity": c, "method": nm, "predictor": pred_kind, "target_mse": mse(b["Y"], pr)})

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "neural_prism_raw.csv", index=False)
    df.groupby(["nonlinearity", "method", "predictor"], as_index=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std")
    ).to_csv(outdir / "neural_prism.csv", index=False)


if __name__ == "__main__":
    main()
