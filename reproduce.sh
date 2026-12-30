#!/usr/bin/env bash
# reproduce.sh — one-command reproduction of all results and figures
#
# Usage:
#   ./reproduce.sh          # full run (5000 RL episodes/seed × 4 envs, ~15 min)
#   ./reproduce.sh --fast   # quick smoke-test (500 RL episodes/seed, ~90 s)
#
# Requirements: CMake ≥ 3.20, C++20 compiler, Python ≥ 3.11
#   pip install -r python/requirements.txt

set -euo pipefail

# ── Preflight checks ──────────────────────────────────────────────────────────
py_ver=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
py_major=$(python3 -c "import sys; print(sys.version_info.major)")
py_minor=$(python3 -c "import sys; print(sys.version_info.minor)")
if [[ "$py_major" -lt 3 ]] || { [[ "$py_major" -eq 3 ]] && [[ "$py_minor" -lt 11 ]]; }; then
    echo "ERROR: Python ≥ 3.11 required (found $py_ver)" >&2
    exit 1
fi

FAST=""
if [[ "${1:-}" == "--fast" ]]; then
    FAST="--fast"
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="$ROOT/build"
RESULTS="$ROOT/results"
PYTHON="$ROOT/python"

START_TS=$(date +%s)

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   market-making-lab — full reproduction pipeline     ║"
if [[ -n "$FAST" ]]; then
echo "║   Mode: FAST (fewer RL episodes, ~90 s)              ║"
else
echo "║   Mode: FULL (5000 eps × 5 seeds × 4 envs, ~15 min) ║"
fi
echo "╚══════════════════════════════════════════════════════╝"

# ── 1. Build C++ ─────────────────────────────────────────────────────────────
echo ""
echo "── [1/6] Building C++ (CMake Release) ──────────────────"
cmake -B "$BUILD" "$ROOT" -DCMAKE_BUILD_TYPE=Release -DMML_BUILD_PYTHON=ON \
      --log-level=WARNING -Wno-dev
cmake --build "$BUILD" -j"$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)" \
      --target mml_eval mml_tests mml_core

# ── 2. Run C++ unit tests ─────────────────────────────────────────────────────
echo ""
echo "── [2/6] Running C++ test suite ────────────────────────"
"$BUILD/mml_tests"

# ── 3. Run C++ evaluation harness (Phase 4) ───────────────────────────────────
echo ""
echo "── [3/6] Classical strategy evaluation (Phase 4) ───────"
"$BUILD/mml_eval"

# ── 4. Train and evaluate RL agent (Phase 5) ──────────────────────────────────
echo ""
echo "── [4/6] PPO training (5 seeds) ───────────────────────"
cd "$PYTHON"
python3 train_ppo.py $FAST

echo ""
echo "── [4b/6] RL evaluation vs classical ──────────────────"
python3 eval_rl.py --json "$RESULTS/phase5_rl.json" $FAST

# ── 5. Generate figures ───────────────────────────────────────────────────────
echo ""
echo "── [5/5] Generating result figures ────────────────────"
python3 plot_results.py --rl "$RESULTS/phase5_rl.json" --save-dir "$RESULTS"

# ── 6. Cross-seed analysis ────────────────────────────────────────────────────
echo ""
echo "── [6/6] Cross-seed analysis ───────────────────────────"
python3 analysis.py --curves "$RESULTS/training_curves.json" --rl "$RESULTS/phase5_rl.json"

END_TS=$(date +%s)
ELAPSED=$(( END_TS - START_TS ))
ELAPSED_FMT=$(printf "%dm %02ds" $(( ELAPSED / 60 )) $(( ELAPSED % 60 )))

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   Done ✓   Elapsed: ${ELAPSED_FMT}$(printf '%*s' $((32 - ${#ELAPSED_FMT})) '')║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║   Figures saved to results/:                         ║"
while IFS= read -r f; do
    printf "║     %-48s ║\n" "$(basename "$f")"
done < <(ls -1 "$RESULTS"/*.png 2>/dev/null)
echo "╚══════════════════════════════════════════════════════╝"
echo ""
echo "  Launch the interactive dashboard:"
echo "    pip install -r python/requirements-app.txt"
echo "    cd python && streamlit run app.py"
