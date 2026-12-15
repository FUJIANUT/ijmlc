"""Figure 7: Semi-synthetic MovieLens, KuaiRand sweep, and real-covariate calibration."""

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
    in_dir = ROOT / "results" / "05_semisynthetic_benchmarks"
    ml = pd.read_csv(in_dir / "movielens_summary.csv")
    kr = pd.read_csv(in_dir / "kuairand_summary.csv")
    cal = pd.read_csv(in_dir / "semisynthetic_calibration.csv")

    fig = plt.figure(figsize=(7.0, 2.95))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.06, 0.24, 1.12, 0.22, 1.04], wspace=0.20)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 4])]

    # Panel a: MovieLens benchmark
    ax = axes[0]
    ml_order = ["Drop-Mixed", "L-Only", "Drop+L", "Use-Mixed", "Anchor-AL", "CORAL-Ridge", "Naive-Residual", "PRISM-linear", "PRISM+L", "Oracle-Residual"]
    sub_ml = ml.set_index("method").loc[ml_order].reset_index()
    ypos = np.arange(len(ml_order))
    ax.barh(ypos, sub_ml["target_mse_mean"], xerr=sub_ml["target_mse_std"], height=0.66,
            color=[PALETTE[m] if m in ("Use-Mixed","PRISM-linear","PRISM+L","Oracle-Residual") else "#899CAA" for m in ml_order], edgecolor="#1E293B", linewidth=0.42, capsize=1.4)
    ax.set_yticks(ypos)
    ax.set_yticklabels([LABELS[m] for m in ml_order], fontsize=8.35)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.22)
    ax.set_xlabel("Target MSE")
    ax.set_title("MovieLens", pad=6)
    ax.grid(True, axis="x")
    add_panel_label(ax, "a", x=-0.59)

    # Panel b: KuaiRand target-kappa sweep (clean scalar log ticks!)
    ax = axes[1]
    kr_sw = kr[kr["variant"] == "state_augmented_L"]
    for m, mk, ls, lw in [
        ("Source-PRISM", "^", "--", 1.55), ("Drop-Mixed", "s", "-.", 1.5),
        ("Use-Mixed", "o", "-", 1.65), ("Drop+L", "D", ":", 1.6),
        ("Oracle-Residual", "o", "--", 1.8), ("PRISM-linear", "o", "-", 2.15), ("PRISM+L", "P", "-", 1.9),
    ]:
        g = kr_sw[kr_sw["method"] == m].sort_values("target_kappa")
        mfc = "none" if m == "Oracle-Residual" else PALETTE[m]
        ax.errorbar(g["target_kappa"], g["target_mse_mean"], yerr=g["target_mse_std"], marker=mk, markersize=6.7 if m=="Oracle-Residual" else 3.8,
                    markerfacecolor=mfc, linestyle=ls, linewidth=lw, capsize=1.6, color=PALETTE[m], label=LABELS[m])
    ax.set_yscale("log")
    ax.set_ylim(0.175, 4.35)
    ax.set_yticks([0.2, 0.3, 0.5, 1.0, 2.0, 4.0])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Imprint slope $\kappa_t$")
    ax.set_ylabel("Target MSE (log scale)")
    ax.set_title("KuaiRand", pad=6)
    ax.grid(True)
    add_panel_label(ax, "b", x=-0.24)

    # Panel c: Target calibration curve on MovieLens & KuaiRand
    ax = axes[2]
    for dname, col, mk in [("MovieLens", "#0072B2", "o"), ("KuaiRand", "#009E73", "s")]:
        g = cal[cal["dataset"] == dname].sort_values("n_cal")
        ax.plot(g["n_cal"], g["mse_mean"], marker=mk, markersize=6.7 if m=="Oracle-Residual" else 3.8, linewidth=1.8, color=col, label=dname)
        ax.fill_between(g["n_cal"], g["mse_mean"], g["mse_p90"], color=col, alpha=0.13)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Target sample size $n$")
    ax.set_yscale("log")
    ax.set_yticks([.12,.25,.5,1,2], labels=["0.12","0.25","0.5","1","2"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Target MSE (log scale)")
    ax.set_title("Calibration size", pad=6)
    ax.grid(True)
    ax.legend(frameon=False, fontsize=8.35, loc="upper right")
    add_panel_label(ax, "c", x=-0.26)

    h_b, l_b = axes[1].get_legend_handles_labels()
    fig.legend(h_b, l_b, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=False, fontsize=8.35, columnspacing=1.0)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"semisynthetic_benchmarks.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
