"""Figure 2: PRISM workflow, calibration split, and predictor training.

Compiles precision vector TikZ schematic (`fig2_prism_overview.tex`) to PDF and 600-DPI PNG.
"""

from __future__ import annotations

from pathlib import Path
from fig1_motivated_example import compile_tikz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def draw(out_dirs: list[Path]) -> None:
    compile_tikz(HERE / "fig2_prism_overview.tex", "figure2_prism_overview", out_dirs)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
