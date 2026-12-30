"""Stress-test the trained PPO agent and classical baselines under hostile markets.

Runs three stress scenarios on the same strategies evaluated in eval_rl.py:
  1. 2x volatility  — doubled news jump size and noise half-range
  2. 3x informed    — tripled informed-trader arrival rate
  3. High inventory — same as baseline but with half the inventory cap (100 units)

Usage:
    python stress_test.py
    python stress_test.py --model ppo_best --fast
    python stress_test.py --json results/stress.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from mml_env import MMLGymEnv, make_sim_config
import mml_core

MODELS_DIR     = pathlib.Path(__file__).parent / "models"
TEST_SEED_BASE = 5000


# ── Agents (same callables as eval_rl.py) ────────────────────────────────────

class FixedSpreadAgent:
    name = "FixedSpread(hs=5)"
    def __call__(self, obs): return 3

class WideSpreadAgent:
    name = "FixedSpread(hs=20)"
    def __call__(self, obs): return 6

class InventorySkewWideAgent:
    name = "InvSkew(hs=20)"
    def __call__(self, obs):
        return 7 if abs(float(obs[1])) > 0.5 else 6

class AdaptiveSpreadAgent:
    """Widens spread when vol_norm (obs[2]) is high, otherwise quotes tight.

    Maps vol_norm in [0, 1] to action index 1..6 (half-spreads 2..20 ticks).
    """
    name = "AdaptiveSpread"

    def __call__(self, obs) -> int:
        vol = float(obs[2])                  # vol_norm ∈ [0, 1]
        inv = abs(float(obs[1]))             # |inv_frac|
        # Base action from vol (actions 2..6 → hs 3..20)
        base = 2 + min(4, int(vol * 5))
        # Widen one more if inventory is large
        if inv > 0.6:
            base = min(6, base + 1)
        return base

class PPOAgent:
    def __init__(self, path: pathlib.Path):
        from stable_baselines3 import PPO
        self._m = PPO.load(str(path))
        self.name = f"PPO({path.stem})"
    def __call__(self, obs):
        a, _ = self._m.predict(obs, deterministic=True)
        return int(a)


# ── Evaluation harness ────────────────────────────────────────────────────────

def evaluate(agent, cfg: mml_core.SimConfig, n_episodes: int, seed_base: int) -> dict:
    env  = MMLGymEnv(cfg)
    pnls, drawdowns = [], []
    n_hit = 0
    for i in range(n_episodes):
        obs, _ = env.reset(options={"seed_offset": seed_base + i})
        done = False
        while not done:
            obs, _, done, _, info = env.step(agent(obs))
        pnls.append(info.get("pnl_ticks", 0.0))
        drawdowns.append(info.get("max_drawdown", 0.0))
        if info.get("hit_cap", False):
            n_hit += 1
    ep = np.array(pnls)
    return {
        "name":          agent.name,
        "mean_pnl":      float(ep.mean()),
        "std_pnl":       float(ep.std(ddof=1)),
        "sharpe":        float(ep.mean() / ep.std(ddof=1)) if ep.std(ddof=1) > 0 else float("nan"),
        "p10":           float(np.percentile(ep, 10)),
        "p90":           float(np.percentile(ep, 90)),
        "mean_drawdown": float(np.mean(drawdowns)),
        "n_hit_cap":     n_hit,
        "episodes_pnl":  [float(x) for x in pnls],
    }


def print_scenario(label: str, rows: list[dict]) -> None:
    bar = "─" * 90
    print(f"\n{bar}")
    print(f"  {label}")
    print(bar)
    hdr = f"  {'Strategy':<22}  {'PnL(mean)':>10}  {'Sharpe':>7}  {'p10':>8}  {'p90':>8}  {'Drawdown':>9}  {'HitCap':>7}"
    print(hdr)
    print("  " + "─" * 86)
    for r in rows:
        star = " *" if "PPO" in r["name"] else ""
        print(f"  {r['name']:<22}  {r['mean_pnl']:>+10.0f}  "
              f"{r['sharpe']:>7.3f}  {r['p10']:>+8.0f}  {r['p90']:>+8.0f}  "
              f"{r['mean_drawdown']:>9.0f}  {r['n_hit_cap']:>7}{star}")
    print(bar)


def build_scenarios(n_ep: int) -> list[tuple[str, mml_core.SimConfig, int]]:
    base = make_sim_config()

    vol2 = make_sim_config()
    vol2.flow.news_jump_size   = 30
    vol2.flow.noise_half_range = 20

    inf3 = make_sim_config()
    inf3.flow.informed_rate = 0.15

    cap_half = make_sim_config()
    cap_half.inventory_cap = 100

    return [
        ("Baseline (normal market, seeds 5000–5199)",          base,     TEST_SEED_BASE),
        ("Stress 1: 2x volatility (news=30t, noise=±20t)",    vol2,     TEST_SEED_BASE + 1000),
        ("Stress 2: 3x informed traders (rate=0.15)",          inf3,     TEST_SEED_BASE + 2000),
        ("Stress 3: half inventory cap (cap=100)",             cap_half, TEST_SEED_BASE + 3000),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ppo_best")
    parser.add_argument("--fast",  action="store_true", help="20 episodes per scenario")
    parser.add_argument("--json",  metavar="FILE")
    args = parser.parse_args()

    n_ep = 20 if args.fast else 100

    model_path = MODELS_DIR / f"{args.model}.zip"
    if not model_path.exists():
        model_path = MODELS_DIR / args.model
    has_ppo = model_path.exists()

    agents: list = [FixedSpreadAgent(), WideSpreadAgent(), InventorySkewWideAgent(),
                    AdaptiveSpreadAgent()]
    if has_ppo:
        agents.append(PPOAgent(model_path))
    else:
        print(f"Warning: PPO model not found at {model_path} — skipping PPO")

    all_results: dict[str, list[dict]] = {}
    for label, cfg, seed_base in build_scenarios(n_ep):
        print(f"\nRunning: {label}")
        rows = []
        for agent in agents:
            print(f"  {agent.name:<24} ...", end="", flush=True)
            r = evaluate(agent, cfg, n_ep, seed_base)
            rows.append(r)
            print(f" PnL={r['mean_pnl']:+.0f}")
        print_scenario(label, rows)
        all_results[label] = rows

    if args.json:
        out = {"n_episodes": n_ep, "scenarios": all_results}
        pathlib.Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"\nResults written to {args.json}")


if __name__ == "__main__":
    main()
