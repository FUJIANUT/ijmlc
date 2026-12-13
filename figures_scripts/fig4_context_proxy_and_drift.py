"""Figure 4: Policy-context proxy quality (sigma_L) and shifting context coupling."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prism.plotting import LABELS, PALETTE, add_panel_label, configure_nature_style

SERIES = [
    ("L-Only", "s", "--", 1.7),
    ("Drop+L", "D", "-.", 1.7),
    ("Drop-Mixed", "^", ":", 1.5),
    ("PRISM-linear", "o", "-", 2.2),
    ("PRISM+L", "P", "-", 1.9),
]


def draw(out_dirs: list[Path]) -> None:
    configure_nature_style()
    in_dir = ROOT / "results" / "02_context_proxy_and_drift"
    pq = pd.read_csv(in_dir / "proxy_quality.csv")
    cf = pd.read_csv(in_dir / "proxy_quality_closed_form.csv").sort_values("sigma_l")
    cd = pd.read_csv(in_dir / "context_drift.csv")

    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.75), gridspec_kw={"wspace": 0.34})

    # Panel a: Proxy noise sweep sigma_L with closed-form overlay and crossover line
    ax = axes[0]
    ax.axvspan(0.042, 0.20, color="#EEF2FF", alpha=0.55, zorder=0)
    for m, mk, ls, lw in SERIES:
        cf_col = "PRISM" if m == "PRISM-linear" else m
        if cf_col in cf.columns:
            ax.plot(cf["sigma_l"], cf[cf_col], color=PALETTE[m], alpha=0.26, linewidth=2.8)
        g = pq[pq["method"] == m].sort_values("sigma_l")
        ax.errorbar(g["sigma_l"], g["target_mse_mean"], yerr=g["target_mse_std"], marker=mk, markersize=4.0,
                    linestyle=ls, linewidth=lw, capsize=1.8, color=PALETTE[m], label=LABELS[m])
    ax.axvline(0.20, color="#475569", linestyle="--", linewidth=0.95)
    ax.text(
        0.225, 0.73,
        "PRISM vs. Drop+L\n$\\sigma_L^* = \\sigma_M/|\\beta| = 0.20$",
        fontsize=6.9, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CBD5E1", lw=0.6),
    )
    ax.text(0.052, 0.76, "$L$ cleaner\nthan $M^{\\mathrm{res}}$", fontsize=6.4, color="#475569")
    ax.set_xscale("log")
    ax.set_xlim(0.043, 2.35)
    ax.set_ylim(0.02, 0.90)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Policy-context noise scale $\sigma_L$ (log scale)")
    ax.set_ylabel("Target MSE")
    ax.set_title(r"Stationary context ($L = S + \epsilon_L$)", pad=6)
    ax.grid(True)
    add_panel_label(ax, "a", x=-0.18)

    # Panel b: Nonstationary context-state coupling L_e = c_e * S + eps_L
    ax = axes[1]
    for m, mk, ls, lw in SERIES + [("Use-Mixed", "v", ":", 1.55)]:
        g = cd[cd["method"] == m].sort_values("context_scale_target", ascending=False)
        ax.errorbar(g["context_scale_target"], g["target_mse_mean"], yerr=g["target_mse_std"], marker=mk, markersize=4.0,
                    linestyle=ls, linewidth=lw, capsize=1.8, color=PALETTE[m], label=LABELS[m])
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_ylim(0.062, 2.85)
    ax.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Target context coupling $c_t$ ($L_t = c_t S + \epsilon_L$, $c_s = 1$)")
    ax.set_ylabel("Target MSE (log scale)")
    ax.set_title("Shifting context-to-state coupling", pad=6)
    ax.grid(True)
    add_panel_label(ax, "b", x=-0.20)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=6, frameon=False, columnspacing=1.1)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"context_proxy_and_drift.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
