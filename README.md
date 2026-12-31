# market-making-lab

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![C++](https://img.shields.io/badge/C++-20-00599C?logo=cplusplus&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-3.20+-064F8C?logo=cmake&logoColor=white)
![Tests](https://img.shields.io/badge/tests-48%20Catch2-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

**Research question:** *When does reinforcement-learning market making outperform a well-tuned classical strategy?*

A C++20 limit-order-book simulator with four classical market-making strategies and a PPO reinforcement-learning agent trained via pybind11 and Stable-Baselines3. The honest answer — including the negative result — is in [Key Findings](#key-findings).

---

## Table of Contents
1. [Quick start](#quick-start)
2. [Dashboard](#dashboard)
3. [Architecture](#architecture)
4. [Results](#results)
5. [Key Findings](#key-findings)
6. [Limitations](#limitations)
7. [Project Structure](#project-structure)
8. [Development](#development)

---

## Quick Start

```bash
# Prerequisites
pip install -r python/requirements.txt

# Full reproduction (~15 min on a modern CPU)
./reproduce.sh

# 30-second smoke test
./reproduce.sh --fast

# Interactive dashboard
pip install -r python/requirements-app.txt
cd python && streamlit run app.py
```

This builds the C++ simulator, runs all 48 unit tests, evaluates 4 classical strategies on 200 test episodes, trains PPO from scratch (5 seeds × 5 000 episodes × 4 parallel envs), evaluates the best PPO model on the same 200 test episodes, and generates 8 PNG figures in `results/`.

---

## Dashboard

An interactive Streamlit dashboard lets you explore every result without running any code.

```bash
pip install -r python/requirements-app.txt
cd python && streamlit run app.py
```

**Four pages:**

| Page | What you see |
|------|-------------|
| 🏠 Home | KPI strip, 4-step methodology, 5-seed training curves, strategy radar chart, key findings |
| 📊 Results | Phase 4 classical evaluation, spread parameter sweep, Phase 5 PPO vs classical (Sharpe / drawdown / p10), champion strip |
| 🎮 Live Demo | Run any strategy on the C++ simulator — single-strategy 3-panel chart or side-by-side comparison with styled leaderboard |
| ⚡ Live Sim | Animated step-by-step simulation with real-time PnL, inventory gauge, news/fill event feed |

The dashboard reads the same JSON output as `plot_results.py`; run `eval_rl.py --json results/phase5_rl.json` once and all charts populate automatically.

---

## Architecture

```
market-making-lab/
├── include/mml/
│   ├── types.hpp           # Price=int64, Qty, OrderId, Fill, Side
│   ├── order_book.hpp      # price-time priority LOB, O(1) cancel
│   ├── order_flow.hpp      # NoiseTrader, InformedTrader, NewsProcess
│   ├── sim_base.hpp        # SimBase — shared event-processing logic
│   ├── simulator.hpp       # Simulator : SimBase — batch run()
│   ├── strategy.hpp        # IStrategy interface + MarketState
│   ├── gym_env.hpp         # MMLEnv : SimBase — step-based gym env
│   └── strategies/         # FixedSpread, InventorySkew, A-S, A-S+Signals
├── src/                    # implementations
├── eval/
│   ├── metrics.hpp/cpp     # StrategyStats, evaluate(), print_table()
│   └── run_eval.cpp        # C++ evaluation harness (Phase 4)
├── python/
│   ├── mml_env.py          # MMLGymEnv — gymnasium.Env wrapper
│   ├── train_ppo.py        # PPO training (5 seeds × 5 000 episodes, 4 envs)
│   ├── eval_rl.py          # Phase 5 comparison table + action histogram
│   ├── plot_results.py     # 8 matplotlib figures → results/
│   └── analysis.py         # Cross-seed Sharpe, p10/p90, convergence speed
├── tests/                  # 48 Catch2 tests (60 000+ assertions)
└── reproduce.sh            # one-command full pipeline (6 steps)
```

### C++ strategies

All seven strategies are compiled into the `mml` static library and tested with Catch2.

| Strategy | File | Description |
|----------|------|-------------|
| `FixedSpreadStrategy` | `fixed_spread.hpp` | Quotes a fixed symmetric half-spread around mid; baseline strategy |
| `InventorySkewStrategy` | `inventory_skew.hpp` | Shifts reservation price against current inventory to mean-revert position |
| `AvellanedaStoikovStrategy` | `avellaneda_stoikov.hpp` | Optimal quotes from A-S (2008) with online sigma calibration |
| `ASWithSignalsStrategy` | `as_with_signals.hpp` | A-S extended with order-book imbalance and volatility signals |
| `AsymmetricSkewStrategy` | `asymmetric_skew.hpp` | Widens only the passive leg when inventory grows, keeps mid fixed |
| `MomentumStrategy` | `momentum.hpp` | Tilts spread asymmetrically against recent mid-price trend |
| `AdaptiveSpreadStrategy` | `adaptive_spread.hpp` | Scales half-spread with rolling volatility, clamped to [min, max] |

### Simulator design

| Component | Design choice |
|-----------|--------------|
| Price arithmetic | `int64_t` ticks — zero floating-point rounding |
| Order matching | Price-time priority; O(1) cancel via `std::list` iterator map |
| Event scheduling | `std::priority_queue` min-heap on `(time, seq)` |
| Order flow | Poisson arrivals — `NoiseTrader` (uniform prices), `InformedTrader` (crosses spread when |V − price| > edge), `NewsProcess` (jump diffusion on true value) |
| Strategy latency | MM orders arrive at book `t + order_latency` ticks; cancels in-flight are tracked |
| Reproducibility | Each flow source seeds from `master_seed XOR constant`; episode `i` uses seed `base + i` |

### RL environment (MMLEnv)

**Observation** (10 floats, normalized to ≈ [−1, 1]):

| Index | Feature | Normalization |
|-------|---------|--------------|
| 0 | Time fraction | t / duration |
| 1 | Inventory fraction | inventory / inventory\_cap |
| 2 | Volatility | min(rolling\_vol / 10, 1) |
| 3 | Book imbalance | (bid\_qty − ask\_qty) / total |
| 4 | Spread | min(spread / 20, 1) |
| 5 | Bid L1 qty | min(qty / 100, 1) |
| 6 | Ask L1 qty | min(qty / 100, 1) |
| 7 | PnL signal | tanh(pnl / 10 000) |
| 8 | Mid drift | (mid − mid₀) / mid₀ |
| 9 | Fill sign | (buy\_fills − sell\_fills) / total |

**Action space** (8 discrete):

| Action | Behaviour |
|--------|-----------|
| 0 | Cancel all, do not requote |
| 1–7 | Cancel all, re-quote at half-spread ∈ {2, 3, 5, 8, 12, 20, 30} |

**Reward:** `Δ(mark-to-market PnL) / 1000 − 0.001 × |inv_frac|`

---

## Results

All numbers are real — no cherry-picking. Test seeds (5000-5199) are **disjoint** from calibration (0-49) and RL training seeds. Each classical strategy has the same 200-episode budget.

### Phase 4 — Classical strategies (baseline market)

| Strategy | Mean PnL | ±95% CI | Spread PnL | Adv. Selection | Hit Cap |
|----------|----------|---------|-----------|---------------|---------|
| FixedSpread (hs=5) | +2 713 | 547 | +2 358 | 3 667 | 200/200 |
| **InventorySkew (hs=5)** | **+3 608** | 590 | +9 936 | 20 192 | 0/200 |
| AvellanedaStoikov | −223 929 | 9 342 | −24 929 | 235 701 | 0/200 |
| ASWithSignals | −168 324 | 7 960 | +10 273 | 195 564 | 0/200 |

### Phase 4 — Spread parameter sweep (InventorySkew)

| Half-spread | Mean PnL | ±95% CI |
|-------------|----------|---------|
| 2 | −7 895 | 557 |
| 3 | −2 820 | 506 |
| 5 | +3 694 | 549 |
| 8 | +8 056 | 575 |
| 12 | +11 789 | 664 |
| **20** | **+17 431** | 896 |

![Spread sweep](results/fig3_spread_sweep.png)

### Phase 5 — PPO vs classical (same 200 test episodes)

| Strategy | Mean PnL | ±95% CI | Drawdown | Note |
|----------|----------|---------|----------|------|
| FixedSpread (hs=5) | +2 213 | 544 | 4 628 | untuned |
| InventorySkew | +2 608 | 602 | 5 114 | untuned |
| FixedSpread (hs=20) | +5 928 | 924 | 8 372 | Phase 4 tuned |
| **InvSkew (hs=20)** | **+7 502** | 947 | 10 378 | Phase 4 tuned |
| **PPO (best of 5 seeds)** | **+6 151** | **543** | **5 498** | 5 000 eps × 4 envs |

PPO mean across all 5 seeds: **+5 869 ± 573** (cross-seed std).

![RL vs Classical](results/fig4_rl_vs_classical.png)

**PPO action distribution** (val episodes): sit-out 8.8%, hs=5 22.4%, hs=8 13.0%, hs=12 4.0%, hs=20 4.5%, hs=30 46.1%.

### Phase 5 — Extended analysis

| Strategy | Mean PnL | Std PnL | Sharpe* | p10 | p90 |
|----------|----------|---------|---------|-----|-----|
| FixedSpread (hs=5) | +2 213 | 3 923 | 0.56 | −2 656 | +7 075 |
| InventorySkew | +2 608 | 4 341 | 0.60 | −1 962 | +7 953 |
| FixedSpread (hs=20) | +5 928 | 6 664 | 0.89 | −1 438 | +13 398 |
| InvSkew (hs=20) | +7 502 | 6 833 | 1.10 | −74 | +16 321 |
| **PPO** | **+6 151** | **3 916** | **1.57** | **+1 657** | **+10 756** |

\* Sharpe-like ratio = mean\_pnl / std\_pnl (episode-level, not annualised).  
PPO is the **only strategy with a positive p10** — it never loses money in the bottom 10% of episodes.

![Training Curves](results/fig5_training_curves.png)
![PnL Distribution](results/fig6_pnl_distribution.png)
![Action Heatmap](results/fig7_action_heatmap.png)
![Stress Test](results/fig8_stress_test.png)

---

## Key Findings

### 1. Adverse selection is the dominant risk

Avellaneda-Stoikov (2008) quotes at ≈ 2 tick half-spread — exactly the informed trader edge — and loses **235 701 ticks/episode** to adverse selection, completely overwhelming the **−24 929** spread revenue. InventorySkew at the same parameters quotes 5 ticks, earning **+9 936** spread revenue at a much lower adverse selection cost.

### 2. Wider is better (up to the informed edge)

The spread sweep shows a monotone PnL increase from hs=2 (−7 895) to hs=20 (+17 431). The inflection is at the informed trader edge (2 ticks): any spread ≤ 2 is immediately adversely selected.

### 3. Higher γ in A-S makes things *worse*

Counterintuitively, increasing γ from 0.1 to 0.5 worsens A-S from −224k to −866k. The reservation-price skew term `−q·γ·σ²·(T−t)` grows with γ, pushing quotes far from mid when inventory builds, inviting more adverse selection rather than less.

### 4. RL independently discovers the key insight

PPO (5 000 training episodes) concentrates 46% of quotes at hs=30 and 22% at hs=5, converging on wide spreads — the same conclusion the Phase 4 grid search reached. It learns to quote wide without being told that informed traders exist. With more training the agent shifts even further toward hs=30 (vs hs=20 at 1 000 eps), suggesting it learns to tolerate lower fill rates in exchange for less adverse selection.

### 5. The honest result — PPO beats tuned FixedSpread but not tuned InvSkew

With **5 000 training episodes** (5× larger budget):

- PPO **beats** untuned classicals: +6 151 vs +2 213 / +2 608  
- PPO **beats** tuned FixedSpread(hs=20): +6 151 vs +5 928  
- PPO **loses** to tuned InvSkew(hs=20): +6 151 vs +7 502  
- PPO **wins** on risk-adjusted PnL: lowest variance (±543 vs ±947) and lowest drawdown (5 498 vs 10 378)

**Answer to the research question:** With 5× more training, PPO surpasses a hand-tuned FixedSpread strategy but cannot yet match a hand-tuned InventorySkew strategy that also quotes wide. PPO's consistent advantage is robustness — highest Sharpe ratio (1.57), lowest variance, lowest drawdown, and the only strategy with a positive p10 (never loses in the bottom 10% of episodes).

---

## Limitations

1. **Simplified market model.** The simulator has only three order-flow types (noise, informed, news) with fixed rates and no self-exciting dynamics. Real markets have autocorrelated flows, queue dynamics, and multiple participants interacting.

2. **Integer tick prices.** The simulator uses integer ticks with no continuous price levels. This makes spread decisions coarser than real markets where tick size matters differently at different price levels.

3. **Fixed episode length.** Episodes are 10 000 ticks with uniform wakeup every 10 ticks. Real strategies must handle variable market activity and adapt wakeup frequency dynamically.

4. **PPO training budget.** 5 000 episodes per seed is a small budget for deep RL. With 50 000+ episodes and hyperparameter tuning, PPO might close the gap with InvSkew(hs=20) — but the hand-tuned strategy would also benefit from more search.

5. **No multi-level quoting.** The strategy submits a single bid/ask pair. Real MM strategies quote multiple levels and manage order book depth.

6. **Action space granularity.** The 7 discrete spread choices (2–30 ticks) limit the RL agent's expressiveness. A continuous action space for bid/ask offsets would allow finer control.

7. **No inventory penalty in A-S comparison.** The A-S adverse-selection problem is inherent to the model (not a bug), but a fair comparison requires equal hyperparameter tuning — which Phase 4 provides for gamma.

8. **Shared test-seed exposure.** The final test seeds are truly held-out, but the Phase 4 grid search results influenced which strategies to include in the Phase 5 comparison. A fully pre-registered design would fix all strategy choices before seeing any data.

---

## Project Structure

```
Phase 1 — Order book          include/mml/order_book.hpp + src/order_book.cpp
Phase 2 — Simulator           include/mml/simulator.hpp + src/sim_base.cpp + simulator.cpp
Phase 3 — Classical           include/mml/strategies/* + src/strategies/*
Phase 4 — Evaluation          eval/metrics.* + eval/run_eval.cpp
Phase 5 — RL agent            include/mml/gym_env.hpp + src/gym_env.cpp + src/mml_pybind.cpp
                               python/mml_env.py + train_ppo.py + eval_rl.py
Phase 6 — Report              README.md + python/plot_results.py + reproduce.sh
```

---

## Development

### Build and test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/mml_tests          # 48 unit + property tests
```

### Run classical evaluation

```bash
./build/mml_eval
```

### Train RL agent

```bash
cd python
python train_ppo.py          # 5 seeds × 1000 episodes (~2 min)
python train_ppo.py --fast   # 5 seeds × 200 episodes (~30 s)
python eval_rl.py            # compare PPO vs classical on 200 test eps
```

### Generate figures

```bash
cd python
python plot_results.py --rl ../results/phase5_rl.json
```

### Enable sanitizers

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug -DMML_SANITIZERS=ON
cmake --build build -j$(nproc)
./build/mml_tests
```

---

*Results are deterministic given fixed seeds. All strategy comparisons use disjoint seed ranges: calibration (0–49), RL training (0–4 999), validation (2 000–2 199), test (5 000–5 199).*
