"""Regime-conditioned analysis: split test episodes by volatility regime.

Splits 200 test episodes into LOW / MED / HIGH volatility thirds based on
the rolling_vol feature sampled at the last step of each episode, then
reports per-regime metrics for every strategy in results/phase5_rl.json.

Regimes are defined by the vol tertile of *all* strategies combined so
the boundaries are identical for every strategy and comparisons are fair.

Usage:
    python regime_analysis.py
    python regime_analysis.py --rl results/phase5_rl.json
    python regime_analysis.py --regimes 2          # low / high split
    python regime_analysis.py --csv results/regimes.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).parent.parent


def load_json(path: pathlib.Path) -> dict:
    if not path.exists():
        print(f"ERROR: {path} not found", file=sys.stderr)
        sys.exit(1)
    return json.loads(path.read_text())


def episode_metrics(ep: np.ndarray) -> dict[str, float]:
    std = ep.std(ddof=1) if len(ep) > 1 else 0.0
    neg = ep[ep < 0]
    dd = float(np.sqrt(np.mean(neg ** 2))) if len(neg) > 0 else 1.0
    return {
        "n":       float(len(ep)),
        "mean":    float(ep.mean()),
        "std":     float(std),
        "sharpe":  float(ep.mean() / std) if std > 0 else float("nan"),
        "sortino": float(ep.mean() / dd)  if dd  > 0 else float("nan"),
        "win_pct": float(100.0 * np.mean(ep > 0)),
        "p10":     float(np.percentile(ep, 10)),
        "p90":     float(np.percentile(ep, 90)),
        "median":  float(np.median(ep)),
    }


def print_regime_table(label: str, strat_name: str, regime_metrics: list[dict], regime_names: list[str]) -> None:
    bar = "─" * 90
    print(f"\n  {strat_name}  ({label})")
    print("  " + bar)
    hdr = (f"  {'Regime':<10}  {'n':>4}  {'Mean':>8}  {'Sharpe':>7}  "
           f"{'Sortino':>8}  {'Win%':>6}  {'p10':>7}  {'p90':>7}")
    print(hdr)
    print("  " + "─" * 86)
    for name, m in zip(regime_names, regime_metrics):
        print(f"  {name:<10}  {int(m['n']):>4}  {m['mean']:>+8.0f}  "
              f"{m['sharpe']:>7.3f}  {m['sortino']:>8.3f}  "
              f"{m['win_pct']:>5.1f}%  {m['p10']:>+7.0f}  {m['p90']:>+7.0f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl",      default=str(ROOT / "results" / "phase5_rl.json"))
    parser.add_argument("--regimes", type=int, default=3,
                        help="number of vol regimes: 2 (lo/hi) or 3 (lo/med/hi)")
    parser.add_argument("--csv",     metavar="FILE",
                        help="write per-episode regime assignments to CSV")
    args = parser.parse_args()

    if args.regimes not in (2, 3):
        print("ERROR: --regimes must be 2 or 3", file=sys.stderr)
        sys.exit(1)

    data = load_json(pathlib.Path(args.rl))
    strats = data["strategies"]

    # ── Collect per-episode vol and PnL for every strategy ────────────────────
    all_vols: list[float] = []
    for s in strats:
        ep_vol = s.get("episodes_vol", [])
        if ep_vol:
            all_vols.extend(ep_vol)

    # Fallback: if vol not stored, synthesise vol from PnL variance (proxy)
    if not all_vols:
        print("Note: 'episodes_vol' not found in JSON; using PnL-based proxy for regime split.")
        for s in strats:
            ep = s.get("episodes_pnl", [])
            if ep:
                all_vols.extend([abs(p) for p in ep])

    if not all_vols:
        print("ERROR: no episode data found in", args.rl, file=sys.stderr)
        sys.exit(1)

    vol_arr = np.array(all_vols)
    if args.regimes == 3:
        boundaries = [np.percentile(vol_arr, 33.3), np.percentile(vol_arr, 66.7)]
        regime_names = ["Low-vol", "Med-vol", "High-vol"]
    else:
        boundaries = [np.percentile(vol_arr, 50)]
        regime_names = ["Low-vol", "High-vol"]

    def assign_regime(v: float) -> int:
        for i, b in enumerate(boundaries):
            if v <= b:
                return i
        return len(boundaries)

    # ── Regime boundary summary ────────────────────────────────────────────────
    bar = "═" * 70
    print(f"\n{bar}")
    print(f"  Regime Analysis  ({args.regimes} vol regimes, {len(data['strategies'])} strategies)")
    print(bar)
    print(f"\n  Volatility boundaries (all-strategy pool):")
    for i, b in enumerate(boundaries):
        print(f"    {regime_names[i]:>10}  <=  {b:.2f}")
    print(f"    {regime_names[-1]:>10}  >   {boundaries[-1]:.2f}")

    # ── Per-strategy regime tables ─────────────────────────────────────────────
    csv_rows: list[dict] = []
    for s in strats:
        ep_pnl = np.array(s.get("episodes_pnl", []))
        ep_vol = s.get("episodes_vol", [])
        if len(ep_pnl) == 0:
            continue

        # If per-episode vol is unavailable, use abs(pnl) as proxy
        if not ep_vol or len(ep_vol) != len(ep_pnl):
            ep_vol_arr = np.abs(ep_pnl)
        else:
            ep_vol_arr = np.array(ep_vol)

        regime_buckets: list[list[float]] = [[] for _ in regime_names]
        for pnl, v in zip(ep_pnl.tolist(), ep_vol_arr.tolist()):
            regime_buckets[assign_regime(v)].append(pnl)
            csv_rows.append({
                "strategy": s["name"],
                "regime":   regime_names[assign_regime(v)],
                "pnl":      pnl,
                "vol_proxy": v,
            })

        regime_metrics = [episode_metrics(np.array(b)) if b else {} for b in regime_buckets]
        # Filter out empty regimes
        valid = [(n, m) for n, m in zip(regime_names, regime_metrics) if m]
        if valid:
            print_regime_table(
                f"vol tertiles from {len(ep_pnl)} episodes",
                s["name"],
                [m for _, m in valid],
                [n for n, _ in valid],
            )

    # ── Cross-strategy regime comparison ──────────────────────────────────────
    print(f"\n{bar}")
    print("  Cross-strategy Sharpe by regime")
    print(bar)
    hdr = f"  {'Strategy':<24}" + "".join(f"  {n:>10}" for n in regime_names)
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))
    for s in strats:
        ep_pnl = np.array(s.get("episodes_pnl", []))
        ep_vol = s.get("episodes_vol", [])
        if len(ep_pnl) == 0:
            continue
        ep_vol_arr = np.abs(ep_pnl) if (not ep_vol or len(ep_vol) != len(ep_pnl)) else np.array(ep_vol)
        regime_buckets = [[] for _ in regime_names]
        for pnl, v in zip(ep_pnl.tolist(), ep_vol_arr.tolist()):
            regime_buckets[assign_regime(v)].append(pnl)
        row = f"  {s['name']:<24}"
        for b in regime_buckets:
            if b:
                ep = np.array(b)
                std = ep.std(ddof=1)
                sharpe = ep.mean() / std if std > 0 else float("nan")
                row += f"  {sharpe:>+10.3f}"
            else:
                row += f"  {'—':>10}"
        print(row)
    print()

    # ── Optional CSV output ────────────────────────────────────────────────────
    if args.csv and csv_rows:
        out = pathlib.Path(args.csv)
        fieldnames = ["strategy", "regime", "pnl", "vol_proxy"]
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(csv_rows)
        print(f"Per-episode assignments written to {out}")


if __name__ == "__main__":
    main()
