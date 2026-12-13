"""Figure 6: Misspecification stress tests and direct action effects on outcome Y."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prism.plotting import LABELS, PALETTE, add_panel_label, configure_nature_style


def draw(out_dirs: list[Path]) -> None:
    configure_nature_style()
    in_dir = ROOT / "results" / "04_boundary_and_direct_effect"
    ms = pd.read_csv(in_dir / "misspecification.csv")
    da = pd.read_csv(in_dir / "direct_action_effect.csv")

    fig, axes = plt.subplots(1, 2, figsize=(6.80, 2.82), gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.32})

    # Panel a: Six misspecification conditions
    ax = axes[0]
    scen_order = [
        ("well_specified", "Well-\nspecified"),
        ("quadratic_action", "Quadratic\naction"),
        ("context_imprint", "Context\nimprint"),
        ("noisy_log", "Noisy\nlog"),
        ("unlogged_state", "Unlogged\nstate"),
        ("combined_stress", "Joint\nstress"),
    ]
    methods_a = ["Use-Mixed", "Drop-Mixed", "Drop+L", "PRISM-linear", "PRISM+L", "Oracle-Residual"]
    x = np.arange(len(scen_order))
    w = 0.125
    offs = (np.arange(len(methods_a)) - (len(methods_a) - 1) / 2) * w
    for off, m in zip(offs, methods_a):
        g = ms[ms["method"] == m].set_index("scenario").loc[[k for k, _ in scen_order]]
        ax.bar(x + off, g["target_mse_mean"], width=w * 0.94, yerr=g["target_mse_std"], capsize=1.2,
               color=PALETTE[m], edgecolor="#1E293B", linewidth=0.38, label=LABELS[m])
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in scen_order], fontsize=6.3)
    ax.set_ylabel("Target MSE")
    ax.set_ylim(0.0, 1.56)
    ax.set_title("Imprint & log misspecification boundaries", pad=6)
    ax.grid(True, axis="y")
    ax.legend(frameon=False, ncol=3, fontsize=6.5, loc="upper left", columnspacing=0.9)
    add_panel_label(ax, "a", x=-0.15)

    # Panel b: Direct action effect on Y (Y = S + delta * A + eps_Y)
    ax = axes[1]
    for m, mk, ls, lw in [
        ("Action-Augmented", "D", ":", 1.55), ("Use-Mixed", "o", "--", 1.65),
        ("Drop-Mixed", "s", "-.", 1.55), ("PRISM-linear", "o", "-", 2.05), ("PRISM+A", "^", "-", 2.15),
    ]:
        g = da[da["method"] == m].sort_values("delta")
        ax.errorbar(g["delta"], g["target_mse_mean"], yerr=g["target_mse_std"], marker=mk, markersize=3.9,
                    linestyle=ls, linewidth=lw, capsize=1.8, color=PALETTE[m], label=LABELS[m])
    ax.set_yscale("log")
    ax.set_ylim(0.055, 22.0)
    ax.set_yticks([0.1, 0.3, 1.0, 3.0, 10.0])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Direct action effect $\delta$ ($Y = S + \delta A_e + \epsilon_Y$)")
    ax.set_ylabel("Target MSE (log scale)")
    ax.set_title("Direct causal effect of action on outcome", pad=6)
    ax.grid(True)
    ax.legend(frameon=False, ncol=2, fontsize=6.45, loc="upper left", columnspacing=0.8)
    add_panel_label(ax, "b", x=-0.20)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"boundary_and_direct_effect.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
