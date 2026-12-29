"""Cross-seed analysis and summary statistics for the PPO training run.

Reads results/training_curves.json (produced by train_ppo.py) and
results/phase5_rl.json (produced by eval_rl.py --json) and prints:
  - Per-seed val PnL and test PnL
  - Cross-seed mean, std, and coefficient of variation
  - Sharpe-like ratio (mean / std) per strategy

Usage:
    python analysis.py
    python analysis.py --curves results/training_curves.json \
                       --rl     results/phase5_rl.json
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).parent.parent


def load_json(path: pathlib.Path) -> dict:
    if not path.exists():
        print(f"ERROR: file not found: {path}", file=sys.stderr)
        sys.exit(1)
    return json.loads(path.read_text())


def print_section(title: str):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print('─' * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curves", default=str(ROOT / "results" / "training_curves.json"))
    parser.add_argument("--rl",     default=str(ROOT / "results" / "phase5_rl.json"))
    args = parser.parse_args()

    curves_data = load_json(pathlib.Path(args.curves))
    rl_data     = load_json(pathlib.Path(args.rl))

    # ── Training summary ──────────────────────────────────────────────────────
    print_section("Training summary (val episodes 2000-2099)")
    curves = curves_data["curves"]
    val_pnls = []
    print(f"  {'Seed':<6}  {'Val PnL':>10}  {'Last checkpoint':>16}")
    for seed_str in sorted(curves, key=int):
        c = curves[seed_str]
        last_pnl = c["mean_pnl"][-1] if c["mean_pnl"] else float("nan")
        val_pnls.append(c["val_pnl"])
        star = " ★" if int(seed_str) == curves_data.get("best_seed", -1) else ""
        print(f"  {seed_str:<6}  {c['val_pnl']:>+10.1f}  {last_pnl:>+16.0f}{star}")

    val_arr = np.array(val_pnls)
    print(f"\n  Cross-seed val PnL:  mean={val_arr.mean():+.1f}  "
          f"std={val_arr.std(ddof=1):.1f}  "
          f"CV={val_arr.std(ddof=1)/abs(val_arr.mean()):.3f}")

    # ── Test episode summary ──────────────────────────────────────────────────
    print_section("Test episode summary (seeds 5000-5199, n=200)")
    strats = rl_data["strategies"]
    hdr = f"  {'Strategy':<24}  {'Mean PnL':>10}  {'Std PnL':>9}  {'Sharpe*':>8}  {'p10':>8}  {'p90':>8}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for s in strats:
        ep = np.array(s.get("episodes_pnl", []))
        if len(ep) == 0:
            print(f"  {s['name']:<24}  (no per-episode data)")
            continue
        sharpe = ep.mean() / ep.std(ddof=1) if ep.std(ddof=1) > 0 else float("nan")
        print(f"  {s['name']:<24}  {ep.mean():>+10.1f}  {ep.std(ddof=1):>9.1f}  "
              f"{sharpe:>8.3f}  {np.percentile(ep,10):>+8.0f}  {np.percentile(ep,90):>+8.0f}")

    print("\n  * Sharpe-like ratio = mean_pnl / std_pnl (episode-level, not annualised)")

    # ── Convergence rate ──────────────────────────────────────────────────────
    print_section("Convergence: episodes to first reach 5 000 PnL threshold")
    threshold = 5000.0
    for seed_str in sorted(curves, key=int):
        c = curves[seed_str]
        crossed = [(ep, pnl) for ep, pnl in zip(c["episodes"], c["mean_pnl"]) if pnl >= threshold]
        if crossed:
            ep, pnl = crossed[0]
            print(f"  seed {seed_str}: ep {ep:>5d}  (pnl={pnl:+.0f})")
        else:
            print(f"  seed {seed_str}: never reached {threshold:+.0f} in training window")


if __name__ == "__main__":
    main()
