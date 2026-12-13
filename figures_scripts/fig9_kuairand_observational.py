"""Figure 9: Natural-variable observational case study on KuaiRand-Pure."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prism.plotting import LABELS, PALETTE, add_panel_label, configure_nature_style


def draw(out_dirs: list[Path]) -> None:
    configure_nature_style()
    in_dir = ROOT / "results" / "07_kuairand_observational"
    daily = pd.read_csv(in_dir / "daily_policy_mix.csv").sort_values("date")
    res20 = pd.read_csv(in_dir / "observational_results.csv")
    res20 = res20[res20["min_n"] == 20]

    fig = plt.figure(figsize=(7.05, 3.05))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.12, 0.82, 0.94, 0.08, 0.94], wspace=0.18)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 4])]

    # Panel a: Daily natural shift in personalized exposure share & overall CTR
    ax = axes[0]
    days = [f"{str(d)[4:6]}/{str(d)[6:8]}" for d in daily["date"]]
    x = np.arange(len(days))
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_linewidth(0.75)
    l1 = ax.plot(x, daily["personalized_share"], marker="o", markersize=3.4, linewidth=1.8, color="#D55E00")[0]
    l2 = ax2.plot(x, daily["ctr"], marker="s", markersize=3.2, linestyle="--", linewidth=1.5, color="#0072B2")[0]
    ax.axvspan(0, 5, color="#D55E00", alpha=0.09)
    ax.axvspan(11, 13, color="#009E73", alpha=0.11)
    ax.text(2.5, 0.505, "Src", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#B45309")
    ax.text(12.0, 0.505, "Tgt", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#047857")
    ax.set_ylim(0.09, 0.525)
    ax2.set_ylim(0.208, 0.315)
    ticks = [0, 5, 10, len(days) - 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([days[i] for i in ticks], rotation=0, fontsize=6.9)
    ax.set_xlabel("Date in 2022 (KuaiRand-Pure)")
    ax.set_ylabel("Personalized exposure share", color="#D55E00")
    ax2.set_ylabel("Observed click rate", color="#0072B2")
    ax.set_title("Natural platform mix shift", pad=6)
    ax.legend([l1, l2], ["Personalized share $A$", "Observed CTR $M$"],
              frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92,
              fontsize=6.0, loc="upper right", bbox_to_anchor=(0.98, 0.86))
    ax.grid(True)
    add_panel_label(ax, "a", x=-0.24)

    order = ["Use-Mixed", "Action-Augmented", "Drop-Mixed", "Drop+L", "IW-Ridge", "CORAL-Ridge", "EnvNorm-Ridge", "CORAL-All", "IW-All", "Source-PRISM", "PRISM-linear", "PRISM+L"]
    for idx, (design, ttl, let, xmax) in enumerate([
        ("temporal_shift", "Temporal mix shift", "b", 2.20),
        ("exposure_regime_split", "Exposure-regime split", "c", 1.82),
    ], start=1):
        ax = axes[idx]
        sub = res20[res20["design"] == design].set_index("method").loc[order].reset_index()
        ypos = np.arange(len(order))
        err_lo = np.maximum(sub["target_mse"] - sub["ci_lo"], 0.0) * 100.0
        err_hi = np.maximum(sub["ci_hi"] - sub["target_mse"], 0.0) * 100.0
        vals = sub["target_mse"] * 100.0
        ax.barh(ypos, vals, xerr=[err_lo, err_hi], height=0.65,
                color=[PALETTE[m] for m in order], edgecolor="#1E293B", linewidth=0.42, capsize=1.4)
        ax.axvline(float(vals.iloc[0]), color="#64748B", linestyle="--", linewidth=0.75, alpha=0.75)
        for yv, v, eh in zip(ypos, vals, err_hi):
            ax.text(v + eh + 0.04, yv, f"{v:.2f}", va="center", ha="left", fontsize=5.9, color="#334155")
        ax.set_yticks(ypos)
        ax.set_yticklabels([LABELS[m] for m in order] if idx == 1 else [""] * len(order), fontsize=6.8)
        ax.invert_yaxis()
        ax.set_xlim(0.0, xmax)
        ax.set_xticks([0.0, 0.5, 1.0, 1.5])
        ax.set_xlabel(r"Target MSE ($\times 10^{-2}$)")
        ax.set_title(ttl, pad=6)
        ax.grid(True, axis="x")
        add_panel_label(ax, let, x=-0.46 if idx == 1 else -0.16)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"kuairand_observational.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
