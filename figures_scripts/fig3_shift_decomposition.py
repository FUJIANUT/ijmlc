"""Figure 3: Exposure-policy (alpha), imprint (kappa), and joint shift decomposition."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prism.plotting import LABELS, PALETTE, add_panel_label, configure_nature_style

STYLES = {
    "Use-Mixed": ("o", "-", 1.75),
    "Drop-Mixed": ("s", "-.", 1.5),
    "Drop+L": ("D", ":", 1.55),
    "Source-PRISM": ("^", "--", 1.7),
    "Causality-Aware-Source": ("v", ":", 1.55),
    "PRISM-linear": ("o", "-", 2.2),
    "PRISM+L": ("P", "-", 1.9),
}


def draw(out_dirs: list[Path]) -> None:
    configure_nature_style()
    in_dir = ROOT / "results" / "01_shift_decomposition"
    df = pd.read_csv(in_dir / "shift_decomposition.csv")
    cf = pd.read_csv(in_dir / "shift_closed_form.csv")

    fig = plt.figure(figsize=(6.85, 2.72))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.04, 0.16, 1.04, 0.44, 1.18], wspace=0.18)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 4])]

    # Panel a: alpha-only shift (fixed kappa_t = 1)
    ax = axes[0]
    sub_a = df[df["regime"] == "alpha_only"]
    for m in ["Use-Mixed", "Drop-Mixed", "Causality-Aware-Source", "Source-PRISM", "PRISM-linear"]:
        g = sub_a[sub_a["method"] == m].sort_values("alpha_target")
        mk, ls, lw = STYLES[m]
        mfc = "none" if m == "Source-PRISM" else PALETTE[m]
        ax.errorbar(g["alpha_target"], g["target_mse_mean"], yerr=g["target_mse_std"], marker=mk, markersize=4.0,
                    markerfacecolor=mfc, linestyle=ls, linewidth=lw, capsize=1.8, color=PALETTE[m], label=LABELS[m])
    ax.axvline(1.0, color="#64748B", linestyle="--", linewidth=0.8)
    ax.text(1.08, 1.86, r"$\alpha_s\!=\!1$", fontsize=6.6, color="#475569")
    ax.set_ylim(-0.02, 2.08)
    ax.set_xlabel(r"Target exposure gain $\alpha_t$ ($\kappa_t = 1$)")
    ax.set_ylabel("Target MSE")
    ax.set_title("Exposure-policy shift only", pad=6)
    ax.grid(True)
    add_panel_label(ax, "a", x=-0.24)

    # Panel b: kappa-only shift (fixed alpha_t = 1) with Proposition 1 closed-form overlay
    ax = axes[1]
    sub_k = df[df["regime"] == "kappa_only"].copy()
    cf_k = cf[cf["regime"] == "kappa_only"].sort_values("kappa_target")
    ax.plot(cf_k["kappa_target"], cf_k["Use-Mixed"], color=PALETTE["Use-Mixed"], alpha=0.28, linewidth=3.4, label="Prop. 1 theory")
    for m in ["Use-Mixed", "Source-PRISM", "Drop-Mixed", "Drop+L", "PRISM-linear", "PRISM+L"]:
        g = sub_k[sub_k["method"] == m].sort_values("kappa_target")
        mk, ls, lw = STYLES[m]
        ax.errorbar(g["kappa_target"], g["target_mse_mean"], yerr=g["target_mse_std"], marker=mk, markersize=3.8,
                    linestyle=ls, linewidth=lw, capsize=1.8, color=PALETTE[m], label=LABELS[m])
    ax.axvline(1.0, color="#64748B", linestyle="--", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_ylim(0.055, 14.5)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Target imprint $\kappa_t$ ($\alpha_t = 1$)")
    ax.set_ylabel("Target MSE (log scale)")
    ax.set_title("Imprint-mechanism shift", pad=6)
    ax.grid(True)
    add_panel_label(ax, "b", x=-0.26)

    # Panel c: Joint shift (alpha_t=2.5, kappa_t=-2.0) horizontal bar comparison
    ax = axes[2]
    sub_j = df[(df["regime"] == "joint") & (np.isclose(df["alpha_target"], 2.5)) & (np.isclose(df["kappa_target"], -2.0))]
    order = ["Source-PRISM", "Use-Mixed", "IW-Ridge", "Anchor-AL", "CORAL-Ridge", "Drop-Mixed", "L-Only", "Drop+L", "PRISM-linear", "PRISM+L"]
    sub_j = sub_j.set_index("method").loc[order].reset_index()
    y_pos = np.arange(len(order))
    ax.barh(y_pos, sub_j["target_mse_mean"], xerr=sub_j["target_mse_std"], height=0.66,
            color=[PALETTE[m] for m in order], edgecolor="#1E293B", linewidth=0.45, capsize=1.5)
    for yv, val in zip(y_pos, sub_j["target_mse_mean"]):
        lbl = f"{val:.1f}" if val >= 10 else f"{val:.2f}" if val >= 1 else f"{val:.3f}"
        ax.text(val * 1.16, yv, lbl, va="center", ha="left", fontsize=6.2, color="#334155")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([LABELS[m] for m in order], fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlim(0.048, 210.0)
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Target MSE ($\alpha_t = 2.5,\ \kappa_t = -2$)")
    ax.set_title("Joint shift comparison", pad=6)
    ax.grid(True, axis="x")
    add_panel_label(ax, "c", x=-0.42)

    handles, labels = axes[1].get_legend_handles_labels()
    for h, l in zip(*axes[0].get_legend_handles_labels()):
        if l not in labels:
            handles.append(h)
            labels.append(l)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=False, columnspacing=1.3)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"shift_decomposition.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
