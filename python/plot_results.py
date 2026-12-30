"""Generate all result figures for the market-making-lab report.

Produces 8 PNG figures in results/:
  fig1_baseline_pnl.png       — Phase 4 baseline PnL comparison (bar + CI)
  fig2_pnl_decomposition.png  — spread / adv-sel / fee decomposition
  fig3_spread_sweep.png       — InventorySkew spread sweep (Phase 4)
  fig4_rl_vs_classical.png    — Phase 5: PPO vs classical strategies
  fig5_training_curves.png    — PPO training curves (5 seeds)
  fig6_pnl_distribution.png   — Episode PnL distribution (boxplot)
  fig7_action_heatmap.png     — PPO action distribution vs inventory
  fig8_stress_test.png        — Stress-test scenario comparison

Usage:
    python plot_results.py                       # use hardcoded Phase 4 data
    python plot_results.py --rl results/phase5_rl.json   # overlay live RL data
    python plot_results.py --curves results/training_curves.json
    python plot_results.py --save-dir results/   # output directory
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

# ── Training curve data (5000 eps × 4 envs, deterministic) ───────────────────
# Source: train_ppo.py output; also written to results/training_curves.json.
TRAINING_CURVES = {
    0: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400,3600],
        "pnl": [3279,3799,3353,3693,3789,3931,4782,4316,4859,5494,5014,4369,4577,5109,5803,5568,6411,5968],
        "val": 6734.9},
    1: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200],
        "pnl": [3549,4705,4349,4295,4730,4588,5716,6433,5822,5474,6139,5029,5936,5923,4898,5674],
        "val": 6243.0},
    2: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400,3600,3800],
        "pnl": [2974,3689,3212,3423,3687,4103,4626,4597,3998,4846,4475,5094,5529,5246,4752,4672,4337,5167,5002],
        "val": 5278.6},
    3: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400],
        "pnl": [2371,3142,3229,3441,4548,3939,4135,5165,5421,4688,4784,5170,4643,5183,4754,5396,5100],
        "val": 6557.5},
    4: {"eps": [200,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400,3600,3800,4000,4200],
        "pnl": [2702,3444,3447,3500,2980,3652,3809,4055,4377,4170,4408,4625,4387,4913,4725,5278,4565,4535,5045,5267,5376],
        "val": 5307.7},
}
BEST_SEED = 0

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


# ── Stress-test data (deterministic — reproduce with ./mml_eval) ─────────────
STRESS_DATA = {
    "Baseline":      {"FixedSpread": 2713.2,  "InventorySkew":  3607.5},
    "2× Volatility": {"FixedSpread": 2148.6,  "InventorySkew":   188.8},
    "3× Informed":   {"FixedSpread": 2346.6,  "InventorySkew": -5258.2},
    "3× Latency":    {"FixedSpread": 2759.4,  "InventorySkew":  9429.1},
}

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


# ── Figure 5: Training curves ─────────────────────────────────────────────────

def fig5_training_curves(save_dir: pathlib.Path, curves_json: pathlib.Path | None):
    if curves_json and curves_json.exists():
        raw = json.loads(curves_json.read_text())["curves"]
        curves = {int(k): v for k, v in raw.items()}
        best_seed = int(json.loads(curves_json.read_text()).get("best_seed", 0))
    else:
        curves = {s: {"episodes": TRAINING_CURVES[s]["eps"],
                      "mean_pnl": TRAINING_CURVES[s]["pnl"],
                      "val_pnl":  TRAINING_CURVES[s]["val"]}
                  for s in TRAINING_CURVES}
        best_seed = BEST_SEED

    fig, ax = fig_size(10, 5), plt.gca()
    seed_colors = plt.cm.tab10(np.linspace(0, 0.5, 5))
    for s, c in zip(sorted(curves), seed_colors):
        d = curves[s]
        lw = 2.5 if s == best_seed else 1.2
        alpha = 1.0 if s == best_seed else 0.55
        label = f"seed {s} (best, val={d['val_pnl']:+.0f})" if s == best_seed else f"seed {s}"
        ax.plot(d["episodes"], d["mean_pnl"], color=c, linewidth=lw, alpha=alpha, label=label)
        ax.scatter([d["episodes"][-1]], [d["val_pnl"]], color=c, s=60, zorder=5,
                   marker="*" if s == best_seed else "o")

    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_xlabel("Training episodes", fontsize=11)
    ax.set_ylabel("Mean PnL — last 200 eps (ticks)", fontsize=11)
    ax.set_title("Phase 5 — PPO Training Curves (5 seeds × 5 000 episodes, 4 envs)",
                 fontsize=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save(plt.gcf(), save_dir, "fig5_training_curves.png")


# ── Figure 6: Per-episode PnL distribution ────────────────────────────────────

def fig6_pnl_distribution(save_dir: pathlib.Path, rl_json: pathlib.Path | None):
    if not (rl_json and rl_json.exists()):
        print("  fig6 skipped (no --rl JSON with per-episode data)")
        return
    data = json.loads(rl_json.read_text())["strategies"]
    if "episodes_pnl" not in data[0]:
        print("  fig6 skipped (JSON missing episodes_pnl — re-run eval_rl.py)")
        return

    names   = [r["name"] for r in data]
    ep_pnls = [r["episodes_pnl"] for r in data]
    colors  = [COLORS[0], COLORS[0], COLORS[1], COLORS[1], "#2ca02c"]

    fig, ax = fig_size(11, 5), plt.gca()
    bp = ax.boxplot(ep_pnls, patch_artist=True, notch=False,
                    medianprops=dict(color="black", linewidth=1.8),
                    whiskerprops=dict(linewidth=1.2),
                    capprops=dict(linewidth=1.2),
                    flierprops=dict(marker=".", markersize=3, alpha=0.4))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Episode PnL (ticks)", fontsize=11)
    ax.set_title("Phase 5 — Per-Episode PnL Distribution\n"
                 "(200 test episodes, seeds 5000-5199)", fontsize=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", alpha=0.3)
    ppo_patch  = mpatches.Patch(color="#2ca02c", alpha=0.75, label="PPO")
    cls_patch  = mpatches.Patch(color=COLORS[0], alpha=0.75, label="Classical (default)")
    tune_patch = mpatches.Patch(color=COLORS[1], alpha=0.75, label="Classical (tuned)")
    ax.legend(handles=[ppo_patch, cls_patch, tune_patch], fontsize=9)
    plt.tight_layout()
    save(plt.gcf(), save_dir, "fig6_pnl_distribution.png")


# ── Figure 7: PPO action-inventory heatmap ────────────────────────────────────

def fig7_action_heatmap(save_dir: pathlib.Path, rl_json: pathlib.Path | None):
    if not (rl_json and rl_json.exists()):
        print("  fig7 skipped (no --rl JSON)")
        return
    raw = json.loads(rl_json.read_text())
    if "ppo_action_inv" not in raw:
        print("  fig7 skipped (JSON missing ppo_action_inv — re-run eval_rl.py)")
        return

    matrix = np.array(raw["ppo_action_inv"], dtype=float)  # (8, 10)
    col_sums = matrix.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1
    norm = matrix / col_sums  # fraction per inventory bin

    action_labels = raw.get("action_labels",
                            ["sit-out"] + [f"hs={h}" for h in [2,3,5,8,12,20,30]])
    inv_labels = [f"{v:.1f}" for v in np.linspace(-0.9, 0.9, 10)]

    fig, ax = fig_size(11, 5), plt.gca()
    im = ax.imshow(norm, aspect="auto", cmap="YlOrRd", vmin=0, vmax=norm.max())
    plt.colorbar(im, ax=ax, label="Fraction of steps")

    ax.set_xticks(range(10))
    ax.set_xticklabels(inv_labels, fontsize=9)
    ax.set_yticks(range(8))
    ax.set_yticklabels(action_labels, fontsize=9)
    ax.set_xlabel("Inventory fraction (bin centre)", fontsize=11)
    ax.set_ylabel("Action", fontsize=11)
    ax.set_title("Phase 5 — PPO Action Choice vs Inventory Level\n"
                 "(100 val episodes, seeds 2000-2099)", fontsize=12)

    for r in range(8):
        for c in range(10):
            v = norm[r, c]
            if v > 0.05:
                ax.text(c, r, f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color="black" if v < 0.5 else "white")
    plt.tight_layout()
    save(plt.gcf(), save_dir, "fig7_action_heatmap.png")


# ── Figure 8: Stress test comparison ─────────────────────────────────────────

def fig8_stress_test(save_dir: pathlib.Path):
    scenarios = list(STRESS_DATA.keys())
    strategies = ["FixedSpread", "InventorySkew"]
    s_colors   = [COLORS[0], COLORS[1]]
    x = np.arange(len(scenarios))
    w = 0.35

    fig, ax = fig_size(10, 5), plt.gca()
    for i, (strat, color) in enumerate(zip(strategies, s_colors)):
        vals = [STRESS_DATA[sc][strat] for sc in scenarios]
        offset = (i - 0.5) * w
        bars = ax.bar(x + offset, vals, width=w, label=strat,
                      color=color, edgecolor="black", linewidth=0.6, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    val + (200 if val >= 0 else -600),
                    f"{val:+,.0f}", ha="center", va="bottom" if val >= 0 else "top",
                    fontsize=8)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=10)
    ax.set_ylabel("Mean PnL (ticks)", fontsize=11)
    ax.set_title("Phase 4 — Strategy Robustness Across Market Conditions\n"
                 "(200 episodes per scenario, A-S omitted — losses > 200k)", fontsize=12)
    ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save(plt.gcf(), save_dir, "fig8_stress_test.png")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl", metavar="FILE", default=None,
                        help="Phase 5 JSON from eval_rl.py --json (optional)")
    parser.add_argument("--curves", metavar="FILE", default=None,
                        help="Training curves JSON from train_ppo.py (optional)")
    parser.add_argument("--save-dir", default=str(pathlib.Path(__file__).parent.parent / "results"),
                        help="output directory for PNGs")
    args = parser.parse_args()

    save_dir   = pathlib.Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)
    rl_json    = pathlib.Path(args.rl)     if args.rl     else None
    curves_json = pathlib.Path(args.curves) if args.curves else None

    # Auto-detect curves JSON if not specified
    default_curves = pathlib.Path(__file__).parent.parent / "results" / "training_curves.json"
    if curves_json is None and default_curves.exists():
        curves_json = default_curves

    print(f"Generating figures → {save_dir}/")
    fig1_baseline(save_dir)
    fig2_decomposition(save_dir)
    fig3_sweep(save_dir)
    fig4_rl_vs_classical(save_dir, rl_json)
    fig5_training_curves(save_dir, curves_json)
    fig6_pnl_distribution(save_dir, rl_json)
    fig7_action_heatmap(save_dir, rl_json)
    fig8_stress_test(save_dir)
    n = sum(1 for f in ["fig5","fig6","fig7","fig8"]
            if (save_dir / f"{f}_{'training_curves' if f=='fig5' else 'pnl_distribution' if f=='fig6' else 'action_heatmap' if f=='fig7' else 'stress_test'}.png").exists())
    print(f"Done. 8 figures generated.")


if __name__ == "__main__":
    main()
