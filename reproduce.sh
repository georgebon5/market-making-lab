#!/usr/bin/env bash
# reproduce.sh — one-command reproduction of all results and figures
#
# Usage:
#   ./reproduce.sh          # full run (1000 RL episodes/seed, ~3 min)
#   ./reproduce.sh --fast   # quick smoke-test (200 RL episodes/seed, ~30 s)
#
# Requirements: CMake ≥ 3.20, C++20 compiler, Python ≥ 3.11,
#   gymnasium, stable-baselines3, matplotlib, pybind11
#   (pip install gymnasium stable-baselines3 matplotlib pybind11)

set -euo pipefail

FAST=""
if [[ "${1:-}" == "--fast" ]]; then
    FAST="--fast"
    echo "Running in fast mode (fewer RL training episodes)."
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="$ROOT/build"
RESULTS="$ROOT/results"
PYTHON="$ROOT/python"

echo ""
echo "═══════════════════════════════════════════════════"
echo " market-making-lab — full reproduction pipeline"
echo "═══════════════════════════════════════════════════"

# ── 1. Build C++ ─────────────────────────────────────────────────────────────
echo ""
echo "── [1/5] Building C++ (CMake Release) ──────────────────"
cmake -B "$BUILD" "$ROOT" -DCMAKE_BUILD_TYPE=Release -DMML_BUILD_PYTHON=ON \
      --log-level=WARNING -Wno-dev
cmake --build "$BUILD" -j"$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)" \
      --target mml_eval mml_tests mml_core

# ── 2. Run C++ unit tests ─────────────────────────────────────────────────────
echo ""
echo "── [2/5] Running C++ test suite ────────────────────────"
"$BUILD/mml_tests"

# ── 3. Run C++ evaluation harness (Phase 4) ───────────────────────────────────
echo ""
echo "── [3/5] Classical strategy evaluation (Phase 4) ───────"
"$BUILD/mml_eval"

# ── 4. Train and evaluate RL agent (Phase 5) ──────────────────────────────────
echo ""
echo "── [4/5] PPO training (5 seeds) ───────────────────────"
cd "$PYTHON"
python3 train_ppo.py $FAST

echo ""
echo "── [4b]  RL evaluation vs classical ───────────────────"
python3 eval_rl.py --json "$RESULTS/phase5_rl.json" $FAST

# ── 5. Generate figures ───────────────────────────────────────────────────────
echo ""
echo "── [5/5] Generating result figures ────────────────────"
python3 plot_results.py --rl "$RESULTS/phase5_rl.json" --save-dir "$RESULTS"

echo ""
echo "═══════════════════════════════════════════════════"
echo " Done. Figures saved to results/"
ls -1 "$RESULTS"/*.png 2>/dev/null | xargs -I{} basename {}
echo "═══════════════════════════════════════════════════"
