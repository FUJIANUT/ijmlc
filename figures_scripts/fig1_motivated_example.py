"""Figure 1: Motivated example and exposure vs. imprint shift dilemma.

Compiles precision vector TikZ schematic (`fig1_motivated_example.tex`) to PDF and 600-DPI PNG.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def compile_tikz(tex_path: Path, stem: str, out_dirs: list[Path]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        shutil.copy2(tex_path, tmp_dir / f"{stem}.tex")
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
            cwd=tmp_dir,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        pdf_file = tmp_dir / f"{stem}.pdf"
        subprocess.run(
            ["pdftoppm", "-png", "-r", "600", "-singlefile", str(pdf_file), str(tmp_dir / stem)],
            check=True,
        )
        png_file = tmp_dir / f"{stem}.png"
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pdf_file, d / f"{stem}.pdf")
            shutil.copy2(png_file, d / f"{stem}.png")


def draw(out_dirs: list[Path]) -> None:
    compile_tikz(HERE / "fig1_motivated_example.tex", "figure1_motivated_example", out_dirs)


if __name__ == "__main__":
    draw([ROOT / "results" / "figures"])
