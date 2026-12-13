#!/usr/bin/env bash
# Python 3.12. Install with python3 -m pip install -r requirements.txt
# Figures 1 and 2 also require pdflatex (standalone, TikZ) and pdftoppm.
# Usage: bash run_all.sh [cache_directory]  (downloads public data if absent).
# To regenerate only figures from summary CSVs: python3 figures_scripts/draw_all_figures.py
set -euo pipefail
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
DATA_DIR="${1:-${ROOT}/data}"

echo "[1/9] Running unit smoke tests..."
python3 -m pytest -q -p no:cacheprovider "${ROOT}/tests/test_smoke.py"

echo "[2/9] Experiment 01: Shift decomposition & multi-source invariant learning..."
python3 "${ROOT}/experiments/01_shift_decomposition.py"

echo "[3/9] Experiment 02: Context proxy quality & nonstationary context drift..."
python3 "${ROOT}/experiments/02_context_proxy_and_drift.py"

echo "[4/9] Experiment 03: Regime map, calibration curves, cross-fitting, LOEO & split D1..."
python3 "${ROOT}/experiments/03_regime_calibration_tuning.py"

echo "[5/9] Experiment 04: Misspecification boundaries & direct action effects..."
python3 "${ROOT}/experiments/04_boundary_and_direct_effect.py"

echo "[6/9] Experiment 05: Semi-synthetic MovieLens & KuaiRand benchmarks..."
python3 "${ROOT}/experiments/05_semisynthetic_benchmarks.py" "${DATA_DIR}"

echo "[7/9] Experiment 06: Neural PRISM under nonlinear outcomes..."
python3 "${ROOT}/experiments/06_neural_prism.py"

echo "[8/9] Experiment 07: KuaiRand natural-variable observational study..."
python3 "${ROOT}/experiments/07_kuairand_observational_case.py" "${DATA_DIR}"

echo "[9/9] Rendering figures..."
python3 "${ROOT}/figures_scripts/draw_all_figures.py"
echo "Results and figures are in ${ROOT}/results/"
