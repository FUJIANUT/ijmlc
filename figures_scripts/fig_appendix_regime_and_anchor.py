"""Appendix Figures: Regime map (luminance-adaptive) and Anchor rho sweep."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prism.plotting import PALETTE, add_panel_label, configure_nature_style


def _luminance(rgba: tuple[float, float, float, float]) -> float:
    return 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]


def draw(out_dirs: list[Path]) -> None:
    configure_nature_style()

    # 1. Regime map (Scope I and Scope II side-by-side, luminance-adaptive cell text)
    reg = pd.read_csv(ROOT / "results" / "03_regime_calibration_tuning" / "regime_map.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw={"wspace": 0.26})
    cmap = plt.get_cmap("viridis")
    vmax = float(max(reg["gain_no_l"].max(), reg["gain_with_l"].max(), 0.05))
    im = None
    for ax, col_name, ttl, let in [
        (axes[0], "gain_no_l", "Context for calibration", "a"),
        (axes[1], "gain_with_l", "Context in the predictor", "b"),
    ]:
        heat = reg.pivot(index="kappa", columns="beta", values=col_name).sort_index(ascending=False)
        mat = heat.to_numpy(float)
        im = ax.pcolormesh(np.arange(mat.shape[1]+1)-.5, np.arange(mat.shape[0]+1)-.5, mat,
                          cmap=cmap, vmin=0, vmax=vmax, edgecolors="white", linewidth=.6)
        ax.invert_yaxis()
        for s in ("top", "right"):
            ax.spines[s].set_visible(True)
            ax.spines[s].set_linewidth(0.6)
        ax.set_xticks(range(len(heat.columns)))
        ax.set_xticklabels([f"{v:g}" for v in heat.columns])
        ax.set_yticks(range(len(heat.index)))
        ax.set_yticklabels([f"{v:g}" for v in heat.index])
        ax.set_xticks(np.arange(-0.5, len(heat.columns), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(heat.index), 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.1, alpha=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.grid(which="major", visible=False)
        ax.set_xlabel(r"Stable signal strength $\beta$")
        if let == "a":
            ax.set_ylabel(r"Imprint strength $|\kappa_e|$", labelpad=5)
        ax.set_title(ttl, pad=6)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = 0.0 if abs(mat[r, c]) < 0.004 else mat[r, c]
                rgba = cmap(np.clip(val / vmax, 0.0, 1.0))
                tcol = "#111827" if _luminance(rgba) > 0.56 else "#FFFFFF"
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=tcol, fontsize=8.35, fontweight="bold")
        add_panel_label(ax, let, x=-0.18)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.03)
    cbar.solids.set_rasterized(False)
    cbar.set_label("Reduction in target MSE")
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"regime_map.{ext}")
    plt.close(fig)

    # 2. Anchor penalty strength rho sweep (no symbol collision with ridge gamma)
    anc = pd.read_csv(ROOT / "results" / "05_semisynthetic_benchmarks" / "anchor_rho_sensitivity.csv")
    sh = pd.read_csv(ROOT / "results" / "01_shift_decomposition" / "shift_decomposition.csv")
    ml = pd.read_csv(ROOT / "results" / "05_semisynthetic_benchmarks" / "movielens_summary.csv")
    syn_k = sh[(sh["regime"] == "kappa_only") & (np.isclose(sh["kappa_target"], -2.0))].set_index("method")["target_mse_mean"]
    ml_m = ml.set_index("method")["target_mse_mean"]

    fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.65), gridspec_kw={"wspace": 0.30})
    refs = [
        ("Synthetic (shift=3.0)", r"Synthetic ($\kappa_s = 1 \to \kappa_t = -2$)",
         (float(syn_k["Drop-Mixed"]), float(syn_k["Drop+L"]), float(syn_k["PRISM-linear"]))),
        ("MovieLens", r"MovieLens ($\kappa_s = 1 \to \kappa_t = -1$)",
         (float(ml_m["Drop-Mixed"]), float(ml_m["Drop+L"]), float(ml_m["PRISM-linear"]))),
    ]
    for ax, (dname, ttl, (r_drop, r_dropl, r_prism)), let in zip(axes, refs, ("a", "b")):
        g = anc[anc["dataset"] == dname].sort_values("rho")
        ax.errorbar(g["rho"], g["anchor_mse_mean"], yerr=g["anchor_mse_std"], marker="o", markersize=4.0,
                    linewidth=1.85, capsize=1.8, color=PALETTE["Anchor-AL"], label="Anchor-AL")
        ax.axhline(r_drop, color=PALETTE["Drop-Mixed"], linestyle="--", linewidth=1.35, label="Drop-Mixed")
        ax.axhline(r_dropl, color=PALETTE["Drop+L"], linestyle=":", linewidth=1.45, label="Drop+L")
        ax.axhline(r_prism, color=PALETTE["PRISM-linear"], linestyle="-", linewidth=1.9, label="PRISM")
        ax.set_xscale("log")
        ax.set_xlabel(r"Anchor penalty strength $\rho$")
        ax.set_ylabel("Target MSE")
        ax.set_title(ttl, pad=6)
        ax.grid(True)
        add_panel_label(ax, let, x=-0.18)
    h_a, l_a = axes[0].get_legend_handles_labels()
    fig.legend(h_a, l_a, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=False, fontsize=8.35, columnspacing=1.5)
    for d in out_dirs:
        for ext in ("pdf", "svg", "png"):
            fig.savefig(d / f"anchor_rho_sensitivity.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
