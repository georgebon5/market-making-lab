# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Added
- `include/mml/strategies/adaptive_spread.hpp` / `src/strategies/adaptive_spread.cpp` — `AdaptiveSpreadStrategy`: inventory-skew with vol-adaptive half-spread (`base_hs + vol_factor × rolling_vol`, clamped to [min, max])
- `python/regime_analysis.py` — splits test episodes into volatility regimes (low / med / high tertiles) and reports per-regime PnL, Sharpe, Sortino, and win-rate for every strategy; optional CSV export via `--csv`
- `Makefile` — convenience targets for the full project lifecycle (`build`, `test`, `eval`, `train`, `stress`, `dashboard`, `lint`, `typecheck`, `fmt`, `asan`, `clean`, `bootstrap`, `walk-forward`)
- `pyproject.toml` — centralised ruff, mypy, and pytest configuration
- `python/tests/` — 31 unit tests for `app_utils.py` and `analysis.py` helpers (pytest)
- `.github/workflows/python.yml` — added `Pytest` CI job alongside existing ruff + mypy
- `tests/test_adaptive_spread.cpp` — 6 Catch2 tests for `AdaptiveSpreadStrategy`
- `tests/test_momentum_strategy.cpp` — 4 Catch2 tests for `MomentumStrategy`
- `tests/test_asymmetric_skew.cpp` — 5 Catch2 tests for `AsymmetricSkewStrategy`
- `eval/json_writer.hpp` / `eval/json_writer.cpp` — `scenarios_to_json()` for structured JSON output from the eval runner
- `eval/run_eval.cpp` — `--json <file>` flag writes all scenario results to a JSON file
- `python/bootstrap.py` — `bootstrap_ci()`, `permutation_test()` helpers with CLI for printing CI tables and PPO vs baseline significance
- `python/walk_forward.py` — rolling-window walk-forward validation with `generate_folds()`, `evaluate_fold()`, `consistency_score()`, and `--json` output
- `python/tests/test_bootstrap.py` — 10 tests for bootstrap CI and permutation test
- `python/tests/test_walk_forward.py` — 17 tests for walk-forward fold generation and consistency scoring
- `.github/workflows/python.yml` — `bootstrap` CI job for dedicated bootstrap test run

### Changed
- `eval/metrics.hpp` / `eval/metrics.cpp` — `StrategyStats` gains `p10`, `p90`, `sharpe` fields; `print_table` now shows Sharpe and p10/p90 columns

---

## [0.6.0] — 2026-12-30

### Added
- `python/stress_test.py` — four hostile-market stress scenarios (baseline, 2× volatility, 3× informed traders, half inventory cap) evaluated against all agents; `--fast` mode for 20-episode quick runs; `--json FILE` output
- `python/app_utils.py` — `win_rate()` and `max_drawdown_from_pnl()` helpers

### Changed
- `python/eval_rl.py` — table now shows p10/p90 columns instead of SprdPnL/AdvSel

---

## [0.5.0] — 2026-12-30

### Added
- `include/mml/strategies/asymmetric_skew.hpp` / `src/strategies/asymmetric_skew.cpp` — `AsymmetricSkewStrategy`: asymmetric quoting that widens the passive side when inventory grows
- `include/mml/strategies/momentum.hpp` / `src/strategies/momentum.cpp` — `MomentumStrategy`: tilts spread direction against the recent mid-price trend, combined with inventory skew
- `.github/workflows/cpp.yml` — matrix CI on ubuntu-24.04 and macos-14 (CMake + Ninja + Catch2)
- `.github/workflows/python.yml` — ruff + mypy on every push/PR

### Changed
- `CMakeLists.txt` — both new strategies added to the `mml` static library
- `eval/run_eval.cpp` — integrates AsymmetricSkew and Momentum into all scenario tables plus the ablation study

---

## [0.4.0] — 2026-12-29

### Added
- `python/analysis.py` — Kelly fraction helper and Kelly output for PPO
- `python/mml_env.py` — expanded module docstring with canonical parameter values
- `python/requirements-dev.txt` — pytest, ruff, mypy pinned
- `.python-version` — pins Python 3.11 for local tooling

---

## [0.3.0] — 2026-12-29

### Added
- Streamlit dashboard (`python/app.py`): Live Sim page with per-step mid-price and inventory chart
- Minimal CSS redesign: `.ph` page headers, `.kpi-row` KPI strip, left-border finding cards
- Methodology pipeline strip on Home page (4-step visual)

### Changed
- All emojis removed from navigation labels and finding titles
- Bar-chart text labels removed (hover-only), spread-sweep annotations removed
- Sidebar: removed Tech Stack and Validation bullet lists, removed GitHub badge

### Fixed
- `TypeError: multiple values for keyword argument 'margin'` — Plotly layout now uses `**{**PLOTLY_THEME, "margin": dict(...)}` to avoid duplicate key

---

## [0.2.0] — 2026-12-28

### Added
- `mml::AvellanedaStoikovStrategy` with online sigma calibration
- `mml::ASWithSignalsStrategy` — A-S + order-book imbalance + volatility signals
- Signal ablation study in `eval/run_eval.cpp`
- A-S gamma sweep and InventorySkew spread sweep
- PPO RL agent trained via stable-baselines3

---

## [0.1.0] — 2026-12-27

### Added
- Core LOB simulator in C++20 (`mml::Simulator`)
- `mml::FixedSpreadStrategy` and `mml::InventorySkewStrategy`
- pybind11 Python extension (`mml_core`)
- Gym-compatible `MMLGymEnv` wrapper (`python/mml_env.py`)
- Streamlit dashboard skeleton (`python/app.py`)
- Catch2 unit tests
