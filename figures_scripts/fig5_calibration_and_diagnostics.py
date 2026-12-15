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

    fig = plt.figure(figsize=(7.05, 2.98))
    grid = fig.add_gridspec(1, 3, wspace=0.55, width_ratios=[1.03,1.04,1.03])
    axes = [fig.add_subplot(grid[0,j]) for j in [0,1]]
    split = grid[0,2].subgridspec(2,1,hspace=.28)
    top=fig.add_subplot(split[0])
    bot=fig.add_subplot(split[1],sharex=top)

    sa_styles = [
        (0.15, "#D55E00", "s", r"$\sigma_A = 0.15$"),
        (0.30, "#009E73", "o", r"$\sigma_A = 0.30$"),
        (0.60, "#0072B2", "^", r"$\sigma_A = 0.60$"),
    ]

    # Panel a: Target MSE learning curve vs calibration sample size n_cal
    ax = axes[0]
    for sa, col, mk, lbl in sa_styles:
        g = cal[cal["sigma_a"] == sa].sort_values("n_cal")
        ax.plot(g["n_cal"], g["mse_mean"], marker=mk, markersize=3.8, linewidth=1.8, color=col, label=lbl)
        ax.fill_between(g["n_cal"], g["mse_mean"], g["mse_p90"], color=col, alpha=0.13)
    ax.axhline(float(cal["drop_l"].iloc[0]), color="#64748B", linestyle="--", linewidth=1.0, label="Drop+L (a)")
    ax.axhline(0.0763, color="#334155", linestyle=":", linewidth=1.1, label="True slope (a)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.058, 5.0)
    ax.set_yticks([0.08, 0.2, 0.5, 1, 2, 4], labels=["0.08", "0.2", "0.5", "1", "2", "4"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Target sample size $n$")
    ax.set_ylabel("Target MSE")
    ax.set_title("Calibration size", pad=6)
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
    ax.set_xlabel(r"Target sample size $n$")
    ax.set_ylabel("Slope MSE")
    ax.set_title("Slope estimation", pad=6)
    ax.grid(True)
    add_panel_label(ax, "b", x=-0.32)
    # Panel c uses a shared horizontal scale and independent vertical scales.
    top.errorbar(ld["lambda"], ld["target_mse_mean"], yerr=ld["target_mse_std"],
                 marker="o", ms=3.8, lw=1.4, capsize=1.8, color=PALETTE["PRISM-linear"])
    bot.plot(ld["lambda"],ld["heldout_d1_mean"],"s--",ms=4,color="#0072B2",label="Held out")
    bot.plot(ld["lambda"],ld["insample_d1_mean"],"x:",ms=5,color="#B94C00",label="In sample")
    for a in [top,bot]:
        a.grid(True,axis="y")
        a.axvline(1,ls="--",color="#7F8E9B",lw=.85,zorder=0)
    top.set_title("Residual strength",pad=6)
    top.set_ylabel("Target MSE")
    top.set_ylim(0,1.0)
    top.tick_params(labelbottom=False)
    bot.set_xlabel(r"Strength $\lambda$")
    bot.set_ylabel(r"$D_1$")
    bot.set_ylim(-.045,.59)
    bot.set_yticks([0,.25,.5])
    bot.set_xticks([0,.5,1,1.5])
    add_panel_label(top,"c",x=-0.31,y=1.18)
    h,l=axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([],[],ls="--",lw=1.25,color="#526779"))
    l.append("Theory (b)")
    fig.legend(h,l,loc="upper center",bbox_to_anchor=(.36,-.046),ncol=3,frameon=False,columnspacing=1.0)
    fig.legend(*bot.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.82,-.046),ncol=1,frameon=False)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"calibration_and_diagnostics.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
