"""Generate all result figures for the market-making-lab report.

Produces 4 PNG figures in results/:
  fig1_baseline_pnl.png       — Phase 4 baseline PnL comparison (bar + CI)
  fig2_pnl_decomposition.png  — spread / adv-sel / fee decomposition
  fig3_spread_sweep.png       — InventorySkew spread sweep (Phase 4)
  fig4_rl_vs_classical.png    — Phase 5: PPO vs classical strategies

Usage:
    python plot_results.py                       # use hardcoded Phase 4 data
    python plot_results.py --rl results/phase5_rl.json   # overlay live RL data
    python plot_results.py --save-dir results/           # output directory
"""
import argparse
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Phase 4 numbers (deterministic — reproduce with ./mml_eval) ──────────────
# 200 test episodes, seeds 5000-5199, baseline SimConfig.
PHASE4_BASELINE = [
    # name,              mean_pnl,  ci95,   spread_pnl, adv_sel,   fee_pnl
    ("FixedSpread",        2713.2,   547.2,   2358.3,    3666.5,    212.5),
    ("InventorySkew",      3607.5,   589.6,   9935.6,   20192.2,    452.9),
    ("AvellanedaStoikov", -223928.6, 9342.1, -24928.8, 235701.2, -10424.9),
    ("ASWithSignals",    -168323.8,  7959.8,  10272.6,  195564.4,  -8209.1),
]

# Phase 4 spread sweep (InventorySkew, 200 episodes, seeds 11000-11199)
SPREAD_SWEEP = [
    # half_spread, mean_pnl, ci95
    (2,   -7894.5,  557.2),
    (3,   -2820.1,  505.5),
    (5,    3694.2,  549.4),
    (8,    8056.1,  574.5),
    (12,  11789.2,  663.9),
    (20,  17430.6,  896.0),
]

# ── Helpers ───────────────────────────────────────────────────────────────────

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
HATCHES = ["", "//", "xx", ".."]


def fig_size(w=10, h=5):
    return plt.figure(figsize=(w, h))


def save(fig, path: pathlib.Path, name: str):
    p = path / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {p}")


# ── Figure 1: Baseline PnL comparison ────────────────────────────────────────

def fig1_baseline(save_dir: pathlib.Path):
    names  = [r[0] for r in PHASE4_BASELINE]
    means  = [r[1] for r in PHASE4_BASELINE]
    ci95s  = [r[2] for r in PHASE4_BASELINE]
    colors = [COLORS[0], COLORS[1], COLORS[3], COLORS[2]]

    fig, ax = fig_size(9, 5), plt.gca()
    xs = np.arange(len(names))
    bars = ax.bar(xs, means, yerr=ci95s, capsize=6,
                  color=colors, edgecolor="black", linewidth=0.6, width=0.55)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Mean PnL (ticks)", fontsize=11)
    ax.set_title("Phase 4 Baseline — Mean PnL ± 95% CI\n(200 test episodes, seeds 5000-5199)",
                 fontsize=12)
    ax.set_ylim(min(means) * 1.15, max(means) * 1.25)
    for bar, mean in zip(bars, means):
        label = f"{mean:+,.0f}"
        ax.text(bar.get_x() + bar.get_width() / 2,
                mean + (max(means) - min(means)) * 0.02,
                label, ha="center", va="bottom", fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save(plt.gcf(), save_dir, "fig1_baseline_pnl.png")


# ── Figure 2: PnL decomposition (spread / adv-sel / fee) ─────────────────────

def fig2_decomposition(save_dir: pathlib.Path):
    names      = [r[0] for r in PHASE4_BASELINE]
    spread_pnl = [r[3] for r in PHASE4_BASELINE]
    adv_sel    = [-r[4] for r in PHASE4_BASELINE]  # cost (negative)
    fee_pnl    = [r[5] for r in PHASE4_BASELINE]

    xs = np.arange(len(names))
    w  = 0.55

    fig, ax = fig_size(9, 5), plt.gca()
    ax.bar(xs, spread_pnl, width=w, label="Spread PnL", color=COLORS[1], edgecolor="black", lw=0.5)
    ax.bar(xs, adv_sel,    width=w, label="Adverse Selection (cost)", color=COLORS[3],
           edgecolor="black", lw=0.5, alpha=0.85)
    ax.bar(xs, fee_pnl,    width=w, label="Maker Rebate", color=COLORS[0],
           edgecolor="black", lw=0.5, bottom=[s + a for s, a in zip(spread_pnl, adv_sel)])

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("PnL (ticks)", fontsize=11)
    ax.set_title("Phase 4 — PnL Decomposition\n(spread revenue − adverse selection cost + fees)",
                 fontsize=12)
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save(plt.gcf(), save_dir, "fig2_pnl_decomposition.png")


# ── Figure 3: Spread sweep ────────────────────────────────────────────────────

def fig3_sweep(save_dir: pathlib.Path):
    hs    = [r[0] for r in SPREAD_SWEEP]
    means = [r[1] for r in SPREAD_SWEEP]
    ci95s = [r[2] for r in SPREAD_SWEEP]

    fig, ax = fig_size(8, 5), plt.gca()
    ax.errorbar(hs, means, yerr=ci95s, fmt="-o", color=COLORS[1],
                capsize=5, linewidth=2, markersize=7, label="mean PnL ± 95% CI")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.axvline(2, color=COLORS[3], linestyle=":", linewidth=1.5,
               label="informed edge = 2 ticks")
    ax.set_xlabel("Half-spread (ticks)", fontsize=11)
    ax.set_ylabel("Mean PnL (ticks)", fontsize=11)
    ax.set_title("Phase 4 — InventorySkew Half-Spread Sweep\n"
                 "(200 episodes, seeds 11000-11199)", fontsize=12)
    ax.set_xticks(hs)
    ax.legend(fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save(plt.gcf(), save_dir, "fig3_spread_sweep.png")


# ── Figure 4: RL vs Classical ─────────────────────────────────────────────────

def fig4_rl_vs_classical(save_dir: pathlib.Path, rl_json: pathlib.Path | None):
    # Phase 5 numbers from live eval (or fallback to our measured values)
    if rl_json and rl_json.exists():
        data = json.loads(rl_json.read_text())["strategies"]
        strats = [(r["name"], r["mean_pnl"], r["ci95"]) for r in data]
    else:
        # Fallback: Phase 5 numbers from our runs
        strats = [
            ("FixedSpread(hs=5)",  2212.5, 543.7),
            ("InventorySkew",      2608.4, 601.7),
            ("FixedSpread(hs=20)", 5928.0, 923.5),
            ("PPO (best)",         4871.4, 524.4),
        ]

    names  = [s[0] for s in strats]
    means  = [s[1] for s in strats]
    ci95s  = [s[2] for s in strats]
    colors = [COLORS[0], COLORS[0], COLORS[1], COLORS[2]]
    colors[-1] = "#2ca02c"  # green for PPO

    fig, ax = fig_size(9, 5), plt.gca()
    xs   = np.arange(len(names))
    bars = ax.bar(xs, means, yerr=ci95s, capsize=6,
                  color=colors, edgecolor="black", linewidth=0.6, width=0.55)

    # Highlight PPO bar with a border
    bars[-1].set_linewidth(2)
    bars[-1].set_edgecolor("darkgreen")

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Mean PnL (ticks)", fontsize=11)
    ax.set_title("Phase 5 — PPO vs Classical Strategies\n"
                 "(200 test episodes, seeds 5000-5199, equal evaluation budget)", fontsize=12)

    for bar, mean, ci in zip(bars, means, ci95s):
        ax.text(bar.get_x() + bar.get_width() / 2,
                mean + ci + max(means) * 0.02,
                f"{mean:+,.0f}", ha="center", va="bottom", fontsize=9)

    ppo_patch  = mpatches.Patch(color="#2ca02c", label="PPO (best of 5 seeds)")
    cls_patch  = mpatches.Patch(color=COLORS[0], label="Classical (default params)")
    tune_patch = mpatches.Patch(color=COLORS[1], label="Classical (Phase 4 tuned)")
    ax.legend(handles=[ppo_patch, cls_patch, tune_patch], fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save(plt.gcf(), save_dir, "fig4_rl_vs_classical.png")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl", metavar="FILE", default=None,
                        help="Phase 5 JSON from eval_rl.py --json (optional)")
    parser.add_argument("--save-dir", default=str(pathlib.Path(__file__).parent.parent / "results"),
                        help="output directory for PNGs")
    args = parser.parse_args()

    save_dir = pathlib.Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)
    rl_json  = pathlib.Path(args.rl) if args.rl else None

    print(f"Generating figures → {save_dir}/")
    fig1_baseline(save_dir)
    fig2_decomposition(save_dir)
    fig3_sweep(save_dir)
    fig4_rl_vs_classical(save_dir, rl_json)
    print("Done. 4 figures generated.")


if __name__ == "__main__":
    main()
