"""Master script to regenerate all vector figures for PRISM R1."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "fig1_motivated_example.py",
    "fig2_prism_overview.py",
    "fig3_shift_decomposition.py",
    "fig4_context_proxy_and_drift.py",
    "fig5_calibration_and_diagnostics.py",
    "fig6_boundary_and_direct_effect.py",
    "fig7_semisynthetic_benchmarks.py",
    "fig8_neural_prism.py",
    "fig9_kuairand_observational.py",
    "fig_appendix_regime_and_anchor.py",
]


def main() -> None:
    for script in SCRIPTS:
        print(f"Rendering {script}...")
        subprocess.run([sys.executable, str(HERE / script)], check=True)
    print("All 11 publication figures rendered successfully.")


if __name__ == "__main__":
    main()
