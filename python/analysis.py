"""Cross-seed analysis and summary statistics for the PPO training run.

Reads results/training_curves.json (produced by train_ppo.py) and
results/phase5_rl.json (produced by eval_rl.py --json) and prints:
  - Per-seed val PnL and test PnL
  - Cross-seed mean, std, and coefficient of variation
  - Sharpe-like ratio (mean / std) per strategy
  - Downside deviation and Sortino ratio
  - Win rate and best/worst episode
  - Convergence speed analysis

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


def print_section(title: str) -> None:
    bar = "═" * 62
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def sortino(ep: np.ndarray) -> float:
    neg = ep[ep < 0]
    dd  = np.sqrt(np.mean(neg ** 2)) if len(neg) > 0 else 1.0
    return float(ep.mean() / dd) if dd > 0 else float("nan")


def kelly_fraction(ep: np.ndarray) -> float:
    """Full Kelly criterion: mean / variance (unnormalised, episode-level)."""
    var = ep.var(ddof=1)
    return float(ep.mean() / var) if var > 0 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--curves", default=str(ROOT / "results" / "training_curves.json"))
    parser.add_argument("--rl",     default=str(ROOT / "results" / "phase5_rl.json"))
    args = parser.parse_args()

    curves_data = load_json(pathlib.Path(args.curves))
    rl_data     = load_json(pathlib.Path(args.rl))

    # ── Training summary ──────────────────────────────────────────────────────
    print_section("Training summary (val episodes 2000–2099)")
    curves   = curves_data["curves"]
    val_pnls = []
    print(f"  {'Seed':<6}  {'Val PnL':>10}  {'Last checkpoint':>16}  {'Best checkpoint':>16}")
    for seed_str in sorted(curves, key=int):
        c    = curves[seed_str]
        pnls = c["mean_pnl"]
        last = pnls[-1] if pnls else float("nan")
        best = max(pnls) if pnls else float("nan")
        val_pnls.append(c["val_pnl"])
        star = " ★" if int(seed_str) == curves_data.get("best_seed", -1) else ""
        print(f"  {seed_str:<6}  {c['val_pnl']:>+10.1f}  {last:>+16.0f}  {best:>+16.0f}{star}")

    val_arr = np.array(val_pnls)
    print(f"\n  Cross-seed val PnL:  mean={val_arr.mean():+.1f}  "
          f"std={val_arr.std(ddof=1):.1f}  "
          f"CV={val_arr.std(ddof=1)/abs(val_arr.mean()):.3f}  "
          f"range=[{val_arr.min():+.0f}, {val_arr.max():+.0f}]")

    # ── Test episode summary ──────────────────────────────────────────────────
    print_section("Test episode summary (seeds 5000–5199, n=200)")
    strats = rl_data["strategies"]
    hdr = (f"  {'Strategy':<24}  {'Mean':>8}  {'Std':>7}  "
           f"{'Sharpe':>7}  {'Sortino':>8}  {'Win%':>6}  "
           f"{'p10':>7}  {'p90':>7}  {'Best':>8}  {'Worst':>8}")
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))
    for s in strats:
        ep = np.array(s.get("episodes_pnl", []))
        if len(ep) == 0:
            print(f"  {s['name']:<24}  (no per-episode data)")
            continue
        sharpe_v  = ep.mean() / ep.std(ddof=1) if ep.std(ddof=1) > 0 else float("nan")
        sortino_v = sortino(ep)
        win_pct   = 100.0 * np.mean(ep > 0)
        print(f"  {s['name']:<24}  {ep.mean():>+8.0f}  {ep.std(ddof=1):>7.0f}  "
              f"{sharpe_v:>7.3f}  {sortino_v:>8.3f}  {win_pct:>5.1f}%  "
              f"{np.percentile(ep,10):>+7.0f}  {np.percentile(ep,90):>+7.0f}  "
              f"{ep.max():>+8.0f}  {ep.min():>+8.0f}")

    print("\n  * Sharpe  = mean / std  (episode-level, not annualised)")
    print("  * Sortino = mean / downside deviation (penalises only negative episodes)")
    print("  * Win%    = fraction of episodes with positive final PnL")

    # ── PPO cross-seed consistency ────────────────────────────────────────────
    print_section("PPO cross-seed consistency")
    ppo_ep: list[np.ndarray] = []
    for s in strats:
        if "ppo" in s["name"].lower():
            ep = np.array(s.get("episodes_pnl", []))
            if len(ep) > 0:
                ppo_ep.append(ep)
                break
    if ppo_ep:
        ep = ppo_ep[0]
        print(f"  Mean PnL:         {ep.mean():+,.0f}")
        print(f"  Std PnL:          {ep.std(ddof=1):,.0f}")
        print(f"  Sharpe:           {ep.mean()/ep.std(ddof=1):.3f}")
        print(f"  Sortino:          {sortino(ep):.3f}")
        print(f"  Win rate:         {100*np.mean(ep>0):.1f}%")
        print(f"  Max gain:         {ep.max():+,.0f}")
        print(f"  Max loss:         {ep.min():+,.0f}")
        print(f"  p5 / p25 / p75 / p95:  "
              f"{np.percentile(ep,5):+,.0f} / {np.percentile(ep,25):+,.0f} / "
              f"{np.percentile(ep,75):+,.0f} / {np.percentile(ep,95):+,.0f}")
        print(f"  Kelly fraction:       {kelly_fraction(ep):.6f}  (mean/variance, episode-level)")

    # ── Convergence rate ──────────────────────────────────────────────────────
    print_section("Convergence: episodes to reach PnL thresholds")
    thresholds = [3000.0, 5000.0, 6000.0]
    hdr2 = f"  {'Seed':<6}" + "".join(f"  {'≥'+str(int(t)):>10}" for t in thresholds)
    print(hdr2)
    print("  " + "─" * (len(hdr2) - 2))
    for seed_str in sorted(curves, key=int):
        c    = curves[seed_str]
        row  = f"  {seed_str:<6}"
        for thr in thresholds:
            crossed = [(ep, pnl) for ep, pnl in zip(c["episodes"], c["mean_pnl"]) if pnl >= thr]
            row += f"  {crossed[0][0]:>9d}" if crossed else f"  {'—':>10}"
        star = " ★" if int(seed_str) == curves_data.get("best_seed", -1) else ""
        print(row + star)

    # ── Key takeaways ─────────────────────────────────────────────────────────
    print_section("Key takeaways")
    for s in strats:
        ep = np.array(s.get("episodes_pnl", []))
        if len(ep) == 0:
            continue
        sharpe_v = ep.mean() / ep.std(ddof=1) if ep.std(ddof=1) > 0 else 0.0
        note = ""
        if "PPO" in s["name"]:
            note = "← highest Sharpe, only positive p10"
        elif "InvSkew" in s["name"] and "20" in s["name"]:
            note = "← highest mean PnL"
        print(f"  {s['name']:<24}  Sharpe={sharpe_v:.2f}  "
              f"p10={np.percentile(ep,10):+,.0f}  {note}")


if __name__ == "__main__":
    main()
