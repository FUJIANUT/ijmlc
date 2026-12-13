"""Figure 5: Target calibration sample size, finite-sample law, and held-out D1."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prism.plotting import PALETTE, add_panel_label, configure_nature_style


def draw(out_dirs: list[Path]) -> None:
    configure_nature_style()
    in_dir = ROOT / "results" / "03_regime_calibration_tuning"
    cal = pd.read_csv(in_dir / "calibration_curve_synthetic.csv")
    ld = pd.read_csv(in_dir / "lambda_and_d1.csv").sort_values("lambda")

    fig = plt.figure(figsize=(6.90, 2.75))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.02, 0.15, 1.02, 0.16, 1.06], wspace=0.20)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 4])]

    sa_styles = [
        (0.15, "#D55E00", "s", r"Low exploration ($\sigma_A = 0.15$)"),
        (0.30, "#009E73", "o", r"Default exploration ($\sigma_A = 0.30$)"),
        (0.60, "#0072B2", "^", r"High exploration ($\sigma_A = 0.60$)"),
    ]

    # Panel a: Target MSE learning curve vs calibration sample size n_cal
    ax = axes[0]
    for sa, col, mk, lbl in sa_styles:
        g = cal[cal["sigma_a"] == sa].sort_values("n_cal")
        ax.plot(g["n_cal"], g["mse_mean"], marker=mk, markersize=3.8, linewidth=1.8, color=col, label=lbl)
        ax.fill_between(g["n_cal"], g["mse_mean"], g["mse_p90"], color=col, alpha=0.13)
    ax.axhline(float(cal["drop_l"].iloc[0]), color="#64748B", linestyle="--", linewidth=1.0, label="Drop+L (same test set)")
    ax.axhline(0.0763, color="#334155", linestyle=":", linewidth=1.1, label="Asymptotic oracle")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.058, 5.0)
    ax.set_yticks([0.08, 0.2, 0.5, 1, 2, 4], labels=["0.08", "0.2", "0.5", "1", "2", "4"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Unlabeled target sample size $n_{e^*}$")
    ax.set_ylabel("Target MSE (mean & P90)")
    ax.set_title("Target calibration curve", pad=6)
    ax.grid(True)
    add_panel_label(ax, "a", x=-0.24)

    # Panel b: Empirical vs exact finite-sample Theorem 1 variance E[(tau_hat - kappa)^2]
    ax = axes[1]
    for sa, col, mk, _ in sa_styles:
        g = cal[cal["sigma_a"] == sa].sort_values("n_cal")
        ax.plot(g["n_cal"], g["theory_tau_mse"], linestyle="--", linewidth=1.5, color=col, alpha=0.88)
        ax.scatter(g["n_cal"], g["emp_tau_mse"], marker=mk, s=18, color=col, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1.8e-4, 3.8)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Unlabeled target sample size $n_{e^*}$")
    ax.set_ylabel(r"Imprint MSE $\mathbb{E}[(\hat{\tau}_{e^*}-\kappa_{e^*})^2]$")
    ax.set_title("Exact finite-sample scaling", pad=6)
    ax.text(
        0.96, 0.95, "Dashed: Thm. 1 exact law\nMarkers: 50-rep empirical",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.55),
    )
    ax.grid(True)
    add_panel_label(ax, "b", x=-0.28)

    # Panel c: Residualization strength lambda vs Target MSE & Held-out vs In-sample D1
    ax = axes[2]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_linewidth(0.75)
    l1 = ax.errorbar(ld["lambda"], ld["target_mse_mean"], yerr=ld["target_mse_std"], marker="o", markersize=3.9,
                     linewidth=2.0, capsize=1.8, color=PALETTE["PRISM-linear"], label="Target MSE")
    l2 = ax2.plot(ld["lambda"], ld["heldout_d1_mean"], marker="s", markersize=3.5, linestyle="--",
                  linewidth=1.6, color="#0072B2", label=r"Held-out $D_1^{\mathrm{oos}}$")[0]
    l3 = ax2.plot(ld["lambda"], ld["insample_d1_mean"], marker="x", markersize=4.0, linestyle=":",
                  linewidth=1.35, color="#D55E00", label=r"In-sample $D_1^{\mathrm{in}}$")[0]
    ax.axvline(1.0, color="#64748B", linestyle="--", linewidth=0.75, alpha=0.7)
    ax.set_ylim(0.02, 1.08)
    ax2.set_ylim(-0.02, 0.62)
    ax.set_xlabel(r"Residualization strength $\lambda$")
    ax.set_ylabel("Target MSE", color=PALETTE["PRISM-linear"])
    ax2.set_ylabel(r"Partial corr. $|\mathrm{corr}(M^{\mathrm{res}}_\lambda, A\mid L)|$", color="#0072B2")
    ax.set_title(r"$\lambda$ sensitivity & split $D_1$", pad=6)
    ax.grid(True)
    ax.legend([l1, l2, l3], ["Target MSE", r"Held-out $D_1^{\mathrm{oos}}$", r"In-sample $D_1^{\mathrm{in}}$"],
              frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92, fontsize=6.1, loc="upper center")
    add_panel_label(ax, "c", x=-0.24)

    h_a, l_a = axes[0].get_legend_handles_labels()
    fig.legend(h_a, l_a, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False, fontsize=6.9, columnspacing=1.2)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"calibration_and_diagnostics.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
