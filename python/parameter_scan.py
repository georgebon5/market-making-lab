"""Grid search over classical strategy parameters.

Evaluates every combination of strategy parameters over N test episodes
and prints a ranked table. Useful for finding robust parameter settings
without overfitting to any single seed.

Strategies supported:
  fixed_spread     — sweep half_spread values
  inventory_skew   — sweep (half_spread, skew_per_unit)
  adaptive_spread  — sweep (base_hs, vol_factor)

Usage:
    python parameter_scan.py --strategy fixed_spread
    python parameter_scan.py --strategy inventory_skew --fast
    python parameter_scan.py --strategy adaptive_spread --json results/scan.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from itertools import product
from typing import Any

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))

ROOT = pathlib.Path(__file__).parent.parent
TEST_SEED_BASE = 5000


def _eval_agent(agent_fn: Any, n_episodes: int, seed_base: int) -> dict:
    """Run agent_fn for n_episodes and return metric dict."""
    from mml_env import MMLGymEnv, make_sim_config
    env = MMLGymEnv(make_sim_config())
    pnls: list[float] = []
    for i in range(n_episodes):
        obs, _ = env.reset(options={"seed_offset": seed_base + i})
        done = False
        while not done:
            obs, _, done, _, info = env.step(agent_fn(obs))
        pnls.append(float(info.get("pnl_ticks", 0.0)))
    ep = np.array(pnls)
    std = ep.std(ddof=1)
    return {
        "mean_pnl": float(ep.mean()),
        "std_pnl":  float(std),
        "sharpe":   float(ep.mean() / std) if std > 0 else float("nan"),
        "p10":      float(np.percentile(ep, 10)),
        "p90":      float(np.percentile(ep, 90)),
        "win_rate": float(np.mean(ep > 0)),
    }


# Action map: action index → half-spread in ticks
_HS_MAP = {0: 0, 1: 2, 2: 3, 3: 5, 4: 8, 5: 12, 6: 20, 7: 30}
_HS_TO_IDX = {v: k for k, v in _HS_MAP.items()}


def _hs_to_action(hs: int) -> int:
    # Find closest available action
    return min(_HS_TO_IDX, key=lambda h: abs(h - hs), default=3)


def scan_fixed_spread(n_episodes: int) -> list[dict]:
    half_spreads = [2, 3, 5, 8, 12, 20, 30]
    results = []
    for hs in half_spreads:
        action = _hs_to_action(hs)
        metrics = _eval_agent(lambda obs, a=action: a, n_episodes, TEST_SEED_BASE)
        results.append({"half_spread": hs, "action": action, **metrics})
    return results


def scan_inventory_skew(n_episodes: int) -> list[dict]:
    half_spreads = [3, 5, 8, 12, 20]
    skews = [0.0, 0.3, 0.5, 1.0]  # skew sensitivity levels
    results = []
    for hs, skew in product(half_spreads, skews):
        # Map skew to action selector: use wider spread when |inv_frac| > threshold
        threshold = 1.0 - skew  # higher skew → lower threshold → widen sooner
        threshold = max(0.1, threshold)
        action_base = _hs_to_action(hs)
        action_wide = min(7, action_base + 1)

        def agent(obs, ab=action_base, aw=action_wide, t=threshold):
            return aw if abs(float(obs[1])) > t else ab

        metrics = _eval_agent(agent, n_episodes, TEST_SEED_BASE)
        results.append({"half_spread": hs, "skew": skew, **metrics})
    return results


def scan_adaptive_spread(n_episodes: int) -> list[dict]:
    base_hs_list = [3, 5, 8, 12]
    vol_factors = [0.0, 0.3, 0.5, 1.0, 2.0]
    results = []
    for base_hs, vf in product(base_hs_list, vol_factors):
        action_base = _hs_to_action(base_hs)

        def agent(obs, ab=action_base, vf_=vf):
            vol = float(obs[2])  # vol_norm ∈ [0, 1]
            inv = abs(float(obs[1]))
            extra = int(vf_ * vol * 3)
            base = ab + extra
            if inv > 0.6:
                base += 1
            return min(7, max(1, base))

        metrics = _eval_agent(agent, n_episodes, TEST_SEED_BASE)
        results.append({"base_hs": base_hs, "vol_factor": vf, **metrics})
    return results


def print_scan_table(rows: list[dict], param_cols: list[str], label: str) -> None:
    rows_sorted = sorted(rows, key=lambda r: r["sharpe"] if not np.isnan(r["sharpe"]) else -999,
                         reverse=True)
    bar = "─" * 90
    print(f"\n{bar}")
    print(f"  {label}  (sorted by Sharpe)")
    print(bar)
    param_hdr = "".join(f"  {c:>12}" for c in param_cols)
    print(f"  {'#':>3}{param_hdr}  {'Mean':>9}  {'Sharpe':>7}  {'p10':>8}  {'p90':>8}  {'Win%':>6}")
    print("  " + "─" * 86)
    for rank, r in enumerate(rows_sorted, 1):
        param_vals = "".join(f"  {r[c]:>12}" for c in param_cols)
        win_pct = r["win_rate"] * 100
        sharpe = r["sharpe"]
        sharpe_str = f"{sharpe:>7.3f}" if not np.isnan(sharpe) else "    nan"
        print(f"  {rank:>3}{param_vals}  {r['mean_pnl']:>+9.0f}  {sharpe_str}  "
              f"{r['p10']:>+8.0f}  {r['p90']:>+8.0f}  {win_pct:>5.1f}%")
    print(bar)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default="inventory_skew",
                        choices=["fixed_spread", "inventory_skew", "adaptive_spread"],
                        help="Strategy to scan (default: inventory_skew)")
    parser.add_argument("--fast", action="store_true",
                        help="Use 20 episodes per combination (fast but noisy)")
    parser.add_argument("--json", metavar="FILE",
                        help="Write results to JSON")
    args = parser.parse_args()

    n_ep = 20 if args.fast else 100

    print(f"\nParameter scan: {args.strategy}  ({n_ep} episodes per config)")

    if args.strategy == "fixed_spread":
        rows = scan_fixed_spread(n_ep)
        param_cols = ["half_spread"]
        label = "FixedSpread half-spread sweep"
    elif args.strategy == "inventory_skew":
        rows = scan_inventory_skew(n_ep)
        param_cols = ["half_spread", "skew"]
        label = "InventorySkew (half_spread × skew) sweep"
    else:
        rows = scan_adaptive_spread(n_ep)
        param_cols = ["base_hs", "vol_factor"]
        label = "AdaptiveSpread (base_hs × vol_factor) sweep"

    print_scan_table(rows, param_cols, label)

    if args.json:
        out = pathlib.Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"strategy": args.strategy, "n_episodes": n_ep, "results": rows}
        out.write_text(json.dumps(payload, indent=2))
        print(f"\nResults written to {args.json}")


if __name__ == "__main__":
    main()
