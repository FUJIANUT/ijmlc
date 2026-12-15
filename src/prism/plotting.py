"""Nature / Science publication plotting presets and Okabe-Ito colorblind-safe palette."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito + Paul Tol muted extensions (colorblind-safe & grayscale-distinct)
PALETTE = {
    "Use-Mixed": "#D55E00",          # Vermilion
    "Use-Mixed+L": "#A63603",        # Dark orange-red
    "Action-Augmented": "#CC79A7",   # Reddish purple
    "Drop-Mixed": "#6E6E6E",         # Neutral grey
    "L-Only": "#8C6D31",             # Warm ochre
    "Drop+L": "#3B5B92",             # Slate blue
    "Anchor-AL": "#E69F00",          # Amber
    "IW-All": "#426492",
    "CORAL-All": "#21766E",
    "IW-Ridge": "#56B4E9",           # Sky blue
    "CORAL-Ridge": "#44AA99",        # Teal
    "EnvNorm-Ridge": "#999933",      # Olive
    "Naive-Residual": "#9E9E9E",     # Light slate
    "Causality-Aware-Source": "#AA4499",  # Violet
    "Source-PRISM": "#2B8CBE",       # Cerulean
    "PRISM-linear": "#008466",       # Bluish green (hero)
    "PRISM+L": "#124F4D",            # Deep emerald
    "PRISM+A": "#117733",            # Forest green
    "PRISM-neural": "#882255",       # Wine
    "Oracle-Residual": "#0072B2",    # Royal blue
    "Oracle-S": "#1A1A1A",           # Near-black
}

LABELS = {
    "Use-Mixed": "Use-Mixed",
    "Use-Mixed+L": "Use-Mixed+L",
    "Action-Augmented": "Action-Augmented",
    "Drop-Mixed": "Drop-Mixed",
    "L-Only": "L-Only",
    "Drop+L": "Drop+L",
    "Anchor-AL": "Anchor-AL",
    "IW-All": "IW-All",
    "CORAL-All": "CORAL-All",
    "IW-Ridge": "IW-Ridge",
    "CORAL-Ridge": "CORAL",
    "EnvNorm-Ridge": "Env-Std",
    "Naive-Residual": "Naive-Residual",
    "Causality-Aware-Source": "CA-Source",
    "Source-PRISM": "Source-PRISM",
    "PRISM-linear": "PRISM",
    "PRISM+L": "PRISM+L",
    "PRISM+A": "PRISM+A",
    "PRISM-neural": "Neural PRISM",
    "Oracle-Residual": "Oracle-Residual",
    "Oracle-S": "Oracle-State",
}


def configure_nature_style() -> None:
    """Apply Nature / Science vector publication typography and spine geometry."""
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.7,
        "axes.labelpad": 3.0,
        "axes.edgecolor": "#253340",
        "axes.axisbelow": True,
        "text.color": "#172936",
        "axes.labelcolor": "#172936",
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.42,
        "legend.borderaxespad": 0.35,
        "lines.linewidth": 1.4,
        "xtick.labelsize": 8.35,
        "ytick.labelsize": 8.35,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 8.35,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "grid.color": "#CBD5E1",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.28,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def add_panel_label(ax: plt.Axes, letter: str, *, x: float = -0.14, y: float = 1.07) -> None:
    """Add bold lowercase Nature-style panel label (a, b, c...)."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.7, fontweight="bold", va="top", ha="left")
