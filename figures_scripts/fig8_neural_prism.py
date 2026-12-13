"""Figure 8: Neural PRISM vs. linear predictor across nonlinear outcome curvature."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prism.plotting import PALETTE, add_panel_label, configure_nature_style

COMBOS = [
    ("Use-Mixed", "mlp", "Use-Mixed", "Use-Mixed (MLP)", "o", "-", 1.7, False),
    ("PRISM", "ridge", "PRISM-linear", "PRISM (Linear Ridge)", "s", "-.", 1.75, False),
    ("Drop-Mixed", "mlp", "Drop-Mixed", "Drop-Mixed (MLP)", "^", ":", 1.6, False),
    ("Drop+L", "mlp", "Drop+L", "Drop+L (MLP)", "D", "--", 1.65, False),
    ("Oracle-Residual", "mlp", "Oracle-Residual", "Oracle-Residual (MLP)", "o", "--", 1.9, True),
    ("PRISM", "mlp", "PRISM-neural", "Neural PRISM (MLP)", "o", "-", 2.15, False),
    ("PRISM+L", "mlp", "PRISM+L", "Neural PRISM+L (MLP)", "P", "-", 1.95, False),
]


def draw(out_dirs: list[Path]) -> None:
    configure_nature_style()
    df = pd.read_csv(ROOT / "results" / "06_neural_prism" / "neural_prism.csv")

    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.65), gridspec_kw={"wspace": 0.30})

    # Panel a: Full-range risk across curvature c
    ax = axes[0]
    for m, pred, pkey, lbl, mk, ls, lw, hollow in COMBOS:
        g = df[(df["method"] == m) & (df["predictor"] == pred)].sort_values("nonlinearity")
        ax.errorbar(
            g["nonlinearity"], g["target_mse_mean"], yerr=g["target_mse_std"],
            marker=mk, markersize=4.5 if hollow else 3.8,
            markerfacecolor="none" if hollow else PALETTE[pkey],
            linestyle=ls, linewidth=lw, capsize=1.8, color=PALETTE[pkey], label=lbl,
            zorder=2 if hollow else 3,
        )
    ax.set_xlabel(r"Outcome curvature $c$ ($Y = S + c(S^2 - 1) + \epsilon_Y$)")
    ax.set_ylabel("Target MSE")
    ax.set_title("Linear vs. neural downstream predictors", pad=6)
    ax.grid(True)
    add_panel_label(ax, "a", x=-0.18)

    # Panel b: Zoomed low-risk MLP comparison (Drop+L vs Neural PRISM vs Oracle)
    ax = axes[1]
    for m, pred, pkey, lbl, mk, ls, lw, hollow in COMBOS[3:]:
        g = df[(df["method"] == m) & (df["predictor"] == pred)].sort_values("nonlinearity")
        ax.errorbar(
            g["nonlinearity"], g["target_mse_mean"], yerr=g["target_mse_std"],
            marker=mk, markersize=4.8 if hollow else 3.9,
            markerfacecolor="none" if hollow else PALETTE[pkey],
            linestyle=ls, linewidth=lw, capsize=1.8, color=PALETTE[pkey], label=lbl,
            zorder=4 if hollow else 3,
        )
    ax.set_ylim(0.04, 0.86)
    ax.set_xlabel(r"Outcome curvature $c$ ($Y = S + c(S^2 - 1) + \epsilon_Y$)")
    ax.set_ylabel("Target MSE (zoomed)")
    ax.set_title("Neural PRISM tracks Oracle-Residual", pad=6)
    ax.grid(True)
    add_panel_label(ax, "b", x=-0.19)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=False, fontsize=6.9, columnspacing=1.1)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"neural_prism.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
