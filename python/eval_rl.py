"""Evaluate the trained PPO agent against classical baselines.

Runs all strategies on the same 200 test episodes (seeds 5000-5199)
to produce a fair comparison table. Classical strategies are run via
the C++ MMLEnv (same simulator, same seeds, same event sequences).

Usage:
    python eval_rl.py                    # requires models/ppo_best.zip
    python eval_rl.py --model seed1      # use a specific seed model
    python eval_rl.py --fast             # 50 episodes (quick check)
"""
import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from mml_env import MMLGymEnv, make_sim_config

MODELS_DIR = pathlib.Path(__file__).parent / "models"
TEST_SEED_BASE  = 5000
N_TEST_EPISODES = 200

# ── Classical strategy runners ────────────────────────────────────────────────
# We re-implement the classical strategies as Python callables so they can
# use the same MMLGymEnv step interface (same C++ simulator, same seeds).

class FixedSpreadAgent:
    """Always choose action 3 (half_spread=5)."""
    name = "FixedSpread(hs=5)"
    def __call__(self, obs): return 3

class InventorySkewAgent:
    """Adjust spread based on inventory: wider when long/short."""
    name = "InventorySkew"
    # obs[1] = inv_frac ∈ [-1, 1]; skew toward wider when |inv| is large
    def __call__(self, obs):
        inv_frac = float(obs[1])
        # Base: action 3 (hs=5); widen to 4 (hs=8) when |inv| > 0.3
        if abs(inv_frac) > 0.3:
            return 4   # hs=8
        return 3       # hs=5

class WideSpreadAgent:
    """Always quote at hs=20 — fixed-spread equivalent of best Phase 4 sweep result."""
    name = "FixedSpread(hs=20)"
    def __call__(self, obs): return 6   # action 6 = hs=20

class InventorySkewWideAgent:
    """InventorySkew with wide base spread: hs=20 when flat, widens to hs=30 when skewed.
    Mirrors the C++ InventorySkewStrategy(hs=20) logic using the available action space.
    obs[1] = inv_frac ∈ [-1, 1].
    """
    name = "InvSkew(hs=20)"
    def __call__(self, obs):
        inv_frac = float(obs[1])
        if abs(inv_frac) > 0.5:
            return 7   # hs=30 — wider to unwind large inventory
        return 6       # hs=20 — base wide spread

# ── PPO agent ─────────────────────────────────────────────────────────────────

class PPOAgent:
    def __init__(self, model_path: pathlib.Path):
        from stable_baselines3 import PPO
        self._model = PPO.load(str(model_path))
        self.name = f"PPO({model_path.stem})"

    def __call__(self, obs):
        action, _ = self._model.predict(obs, deterministic=True)
        return int(action)

# ── Evaluation harness ────────────────────────────────────────────────────────

def evaluate_agent(agent, n_episodes: int, seed_base: int) -> dict:
    cfg = make_sim_config()
    env = MMLGymEnv(cfg)
    pnls, drawdowns, invs, spread_pnls, adv_sels, fill_counts = [], [], [], [], [], []
    n_hit_cap = 0

    for i in range(n_episodes):
        obs, _ = env.reset(options={"seed_offset": seed_base + i})
        done = False
        while not done:
            action = agent(obs)
            obs, _, done, _, info = env.step(action)
        pnls.append(info.get("pnl_ticks", 0.0))
        drawdowns.append(info.get("max_drawdown", 0.0))
        invs.append(abs(info.get("final_inventory", 0)))
        spread_pnls.append(info.get("spread_pnl_ticks", 0.0))
        adv_sels.append(info.get("adv_selection_ticks", 0.0))
        fill_counts.append(info.get("fill_count", 0))
        if info.get("hit_cap", False):
            n_hit_cap += 1

    n = len(pnls)
    mean_pnl = np.mean(pnls)
    std_pnl  = np.std(pnls, ddof=1)
    ci95     = 1.96 * std_pnl / np.sqrt(n)

    return {
        "name":            agent.name,
        "mean_pnl":        float(mean_pnl),
        "std_pnl":         float(std_pnl),
        "ci95":            float(ci95),
        "mean_spread_pnl": mean(spread_pnls),
        "mean_adv_sel":    mean(adv_sels),
        "mean_drawdown":   mean(drawdowns),
        "fill_rate":       mean(fill_counts),
        "n_hit_cap":       n_hit_cap,
        "episodes_pnl":    [float(x) for x in pnls],
        "episodes_drawdown": [float(x) for x in drawdowns],
    }

def mean(lst): return float(np.mean(lst))


def print_table(rows: list[dict]):
    bar = "═" * 108
    hdr = (f"  {'Strategy':<24}  {'PnL(mean)':>10}  {'±95%CI':>8}  "
           f"{'Sharpe':>7}  {'p10':>8}  {'p90':>8}  "
           f"{'Drawdown':>9}  {'FillRate':>8}  {'HitCap':>7}")
    print(f"\n{bar}")
    print(hdr)
    print(f"  {'─' * 104}")
    for r in rows:
        ep     = np.asarray(r.get("episodes_pnl", []))
        sharpe = ep.mean() / ep.std(ddof=1) if len(ep) > 1 and ep.std(ddof=1) > 0 else float("nan")
        p10    = float(np.percentile(ep, 10)) if len(ep) > 0 else float("nan")
        p90    = float(np.percentile(ep, 90)) if len(ep) > 0 else float("nan")
        star   = " ★" if "PPO" in r["name"] else ""
        print(f"  {r['name']:<24}  {r['mean_pnl']:>10.1f}  {r['ci95']:>8.1f}  "
              f"{sharpe:>7.3f}  {p10:>+8.0f}  {p90:>+8.0f}  "
              f"{r['mean_drawdown']:>9.1f}  {r['fill_rate']:>8.1f}  {r['n_hit_cap']:>7}{star}")
    print(bar)
    print("  ★ = RL agent   Sharpe = mean_pnl / std_pnl (episode-level)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ppo_best",
                        help="model stem in models/ dir (default: ppo_best)")
    parser.add_argument("--fast", action="store_true",
                        help="50 test episodes (quick check)")
    parser.add_argument("--json", metavar="FILE",
                        help="write results as JSON to this file")
    args = parser.parse_args()

    n_episodes = 50 if args.fast else N_TEST_EPISODES
    seed_base  = TEST_SEED_BASE

    model_path = MODELS_DIR / f"{args.model}.zip"
    if not model_path.exists():
        # Try without .zip
        model_path = MODELS_DIR / args.model
    if not model_path.exists():
        print(f"ERROR: model not found: {model_path}")
        sys.exit(1)

    agents = [
        FixedSpreadAgent(),
        InventorySkewAgent(),
        WideSpreadAgent(),
        InventorySkewWideAgent(),
        PPOAgent(model_path),
    ]

    print(f"\nEvaluating {n_episodes} test episodes (seeds {seed_base}–{seed_base+n_episodes-1})")
    print(f"PPO model: {model_path.stem}")

    results = []
    for agent in agents:
        print(f"  {agent.name:<24} ...", end="", flush=True)
        r = evaluate_agent(agent, n_episodes, seed_base)
        results.append(r)
        print(f" done  PnL={r['mean_pnl']:+.0f} ± {r['ci95']:.0f}")

    print_table(results)

    # Action distribution + action-inventory heatmap for PPO
    print("\nPPO action distribution (100 val episodes):")
    cfg = make_sim_config()
    env = MMLGymEnv(cfg)
    action_counts = np.zeros(8, dtype=int)
    N_INV_BINS = 10
    action_inv = np.zeros((8, N_INV_BINS), dtype=int)
    inv_bin_edges = np.linspace(-1.0, 1.0, N_INV_BINS + 1)
    ppo_agent = PPOAgent(model_path)
    for i in range(100):
        obs, _ = env.reset(options={"seed_offset": 2000 + i})
        done = False
        while not done:
            a = ppo_agent(obs)
            action_counts[a] += 1
            inv_frac = float(obs[1])
            inv_bin = int(np.clip(np.digitize(inv_frac, inv_bin_edges[1:]), 0, N_INV_BINS - 1))
            action_inv[a, inv_bin] += 1
            obs, _, done, _, _ = env.step(a)
    total = action_counts.sum()
    labels = ["sit-out"] + [f"hs={h}" for h in [2,3,5,8,12,20,30]]
    for i, (lbl, cnt) in enumerate(zip(labels, action_counts)):
        print(f"  action {i} ({lbl:<10}): {cnt:5d}  ({100*cnt/total:.1f}%)")

    # Optionally write JSON for downstream tools (e.g. plot_results.py)
    if args.json:
        import json
        out = {
            "n_episodes":      n_episodes,
            "test_seed_base":  seed_base,
            "strategies":      results,
            "ppo_action_inv":  action_inv.tolist(),
            "action_labels":   labels,
        }
        pathlib.Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"\nResults written to {args.json}")


if __name__ == "__main__":
    main()
