"""PnL attribution: decompose episode PnL into spread revenue, adverse selection, and fees.

Reads results/phase5_rl.json and prints a decomposition table showing how
much of each strategy's PnL comes from (a) quoting the spread, (b) adverse
selection costs, and (c) maker-rebate / taker-fee PnL.

Also supports a regime-conditioned breakdown when --regime-csv is supplied.

Usage:
    python pnl_attribution.py
    python pnl_attribution.py --rl results/phase5_rl.json
    python pnl_attribution.py --regime-csv results/regimes.csv
"""
from __future__ import annotations

import argparse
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


def _fmt(v: float) -> str:
    return f"{v:>+10.1f}"


def print_attribution_table(strats: list[dict], title: str = "PnL Attribution") -> None:
    bar = "═" * 100
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)
    hdr = (f"  {'Strategy':<24}  {'Mean PnL':>10}  {'SprdPnL':>10}  "
           f"{'AdvSel':>10}  {'FeePnL':>10}  "
           f"{'Sprd%':>7}  {'AdvSel%':>8}  {'Fee%':>6}")
    print(hdr)
    print("  " + "─" * 94)
    for s in strats:
        mean  = s.get("mean_pnl", 0.0)
        sprd  = s.get("mean_spread_pnl", float("nan"))
        adv   = s.get("mean_adv_selection", float("nan"))
        fee   = s.get("mean_fee_pnl", float("nan"))

        gross = abs(mean) if abs(mean) > 0 else 1.0
        def pct(v: float) -> str:
            if np.isnan(v):
                return f"{'—':>7}"
            return f"{100*v/gross:>+7.1f}%"

        print(f"  {s['name']:<24}  {_fmt(mean)}  {_fmt(sprd) if not np.isnan(sprd) else '       —   '}  "
              f"{_fmt(-adv) if not np.isnan(adv) else '       —   '}  "
              f"{_fmt(fee) if not np.isnan(fee) else '       —   '}  "
              f"{pct(sprd)}  {pct(-adv)}  {pct(fee)}")
    print(bar)
    print("  * AdvSel shown as cost (negated): higher is worse")
    print("  * Sprd% / AdvSel% / Fee% are fractions of |mean PnL|")


def regime_attribution(csv_rows: list[dict]) -> None:
    """Group rows by strategy + regime and print mean PnL per bucket."""
    from collections import defaultdict
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in csv_rows:
        buckets[(row["strategy"], row["regime"])].append(float(row["pnl"]))

    strategies  = sorted({k[0] for k in buckets})
    regimes     = sorted({k[1] for k in buckets})

    bar = "─" * 80
    print(f"\n{bar}")
    print("  Regime-conditioned mean PnL")
    print(bar)
    hdr = f"  {'Strategy':<24}" + "".join(f"  {r:>14}" for r in regimes)
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))
    for s in strategies:
        row = f"  {s:<24}"
        for r in regimes:
            vals = buckets.get((s, r), [])
            if vals:
                row += f"  {np.mean(vals):>+14.0f}"
            else:
                row += f"  {'—':>14}"
        print(row)
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl",          default=str(ROOT / "results" / "phase5_rl.json"))
    parser.add_argument("--regime-csv",  metavar="FILE", default=None)
    args = parser.parse_args()

    data   = load_json(pathlib.Path(args.rl))
    strats = data["strategies"]

    print_attribution_table(strats, "PnL Attribution — baseline (200 test episodes)")

    if args.regime_csv:
        import csv
        p = pathlib.Path(args.regime_csv)
        if not p.exists():
            print(f"WARNING: {p} not found, skipping regime breakdown", file=sys.stderr)
        else:
            with p.open() as f:
                rows = list(csv.DictReader(f))
            regime_attribution(rows)


if __name__ == "__main__":
    main()
