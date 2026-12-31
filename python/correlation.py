"""Cross-strategy return correlation analysis.

Computes the Pearson correlation matrix of per-episode PnL across all
strategies in phase5_rl.json. Useful for checking whether strategies
are diversifiable (low correlation) or redundant (high correlation).

Usage:
    python correlation.py
    python correlation.py --rl results/phase5_rl.json
    python correlation.py --csv results/correlation.csv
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


def pairwise_correlation(episodes: dict[str, np.ndarray]) -> dict[tuple[str, str], float]:
    """Compute Pearson correlation for every pair of strategies.

    Args:
        episodes: mapping of strategy name → 1-D array of episode PnLs.

    Returns:
        Dict mapping (name_a, name_b) → correlation in [-1, 1].
    """
    names = list(episodes.keys())
    result: dict[tuple[str, str], float] = {}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if len(episodes[a]) == 0 or len(episodes[b]) == 0:
                result[(a, b)] = float("nan")
                continue
            # Align lengths
            n = min(len(episodes[a]), len(episodes[b]))
            x, y = episodes[a][:n], episodes[b][:n]
            if x.std() == 0 or y.std() == 0:
                result[(a, b)] = float("nan")
            else:
                result[(a, b)] = float(np.corrcoef(x, y)[0, 1])
    return result


def print_correlation_matrix(episodes: dict[str, np.ndarray]) -> None:
    names = list(episodes.keys())
    corr = pairwise_correlation(episodes)
    n = len(names)

    col_w = max(len(nm) for nm in names) + 2
    bar = "─" * (col_w + n * 8 + 2)
    print(f"\n{bar}")
    print("  Cross-Strategy PnL Correlation Matrix")
    print(bar)
    # Header
    hdr = " " * col_w
    for nm in names:
        hdr += f"  {nm[:6]:>6}"
    print("  " + hdr)
    print("  " + "─" * (len(hdr)))
    for a in names:
        row = f"{a:<{col_w}}"
        for b in names:
            v = corr.get((a, b), float("nan"))
            if np.isnan(v):
                row += f"  {'—':>6}"
            else:
                row += f"  {v:>6.3f}"
        print("  " + row)
    print(bar)
    print("  * Values near +1 = strategies move together (redundant)")
    print("  * Values near  0 = uncorrelated (diversifiable)")
    print("  * Values near -1 = strategies hedge each other")
    print()

    # Highlight low-correlation pairs
    pairs = [(a, b, corr[(a, b)])
             for i, a in enumerate(names)
             for j, b in enumerate(names)
             if i < j and not np.isnan(corr.get((a, b), float("nan")))]
    pairs.sort(key=lambda x: abs(x[2]))
    if pairs:
        print("  Most diversifiable pairs (lowest |corr|):")
        for a, b, c in pairs[:3]:
            print(f"    {a:<24} vs {b:<24}  r={c:+.3f}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl",  default=str(ROOT / "results" / "phase5_rl.json"))
    parser.add_argument("--csv", metavar="FILE", help="Save correlation matrix to CSV")
    args = parser.parse_args()

    data   = load_json(pathlib.Path(args.rl))
    strats = data["strategies"]

    episodes: dict[str, np.ndarray] = {}
    for s in strats:
        ep = s.get("episodes_pnl", [])
        if ep:
            episodes[s["name"]] = np.array(ep, dtype=float)

    if not episodes:
        print("ERROR: no episodes_pnl found in JSON — re-run eval_rl.py", file=sys.stderr)
        sys.exit(1)

    print_correlation_matrix(episodes)

    if args.csv:
        names = list(episodes.keys())
        corr = pairwise_correlation(episodes)
        out = pathlib.Path(args.csv)
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["strategy_a", "strategy_b", "correlation"])
            for a in names:
                for b in names:
                    w.writerow([a, b, corr.get((a, b), "")])
        print(f"Correlation matrix written to {out}")


if __name__ == "__main__":
    main()
