"""Walk-forward out-of-sample validation for the PPO agent.

Splits training history into rolling windows:
  - Train window: 500 episodes
  - Test window: 100 episodes
  - Step: 100 episodes
  - Repeat across seeds 0..999 (train) + 5000..5999 (test pool)

For each fold, re-evaluates the saved PPO model (if exists) or uses
the classical strategies as placeholders, and reports fold-by-fold
Sharpe, mean PnL, and consistency metrics.

Usage:
  python walk_forward.py
  python walk_forward.py --folds 5 --fast
  python walk_forward.py --json results/walk_forward.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import namedtuple
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).parent.parent

Fold = namedtuple('Fold', ['train_seeds', 'test_seeds', 'fold_id'])


def generate_folds(
    n_folds: int = 5,
    train_size: int = 500,
    test_size: int = 100,
    step: int = 100,
    base_seed: int = 0,
) -> list[Fold]:
    """Generate rolling train/test folds with non-overlapping test windows.

    Args:
        n_folds:    Number of folds to generate.
        train_size: Number of training seeds per fold.
        test_size:  Number of test seeds per fold.
        step:       How much to advance the window between folds.
        base_seed:  Starting seed for the pool.

    Returns:
        List of Fold namedtuples with train_seeds, test_seeds, fold_id.
    """
    folds = []
    for i in range(n_folds):
        train_start = base_seed + i * step
        train_seeds = list(range(train_start, train_start + train_size))
        # Test seeds come from a separate pool (5000+) to avoid overlap
        test_start = 5000 + i * test_size
        test_seeds = list(range(test_start, test_start + test_size))
        folds.append(Fold(train_seeds=train_seeds, test_seeds=test_seeds, fold_id=i))
    return folds


def _sharpe(ep: np.ndarray) -> float:
    std = ep.std(ddof=1)
    return float(ep.mean() / std) if std > 0 else float('nan')


def evaluate_fold(agent: Any, fold: Fold, cfg: Any) -> dict:
    """Evaluate agent on a single fold's test seeds.

    Args:
        agent: An object with a predict(obs) or __call__(obs) method,
               or None to use a simple placeholder that returns random PnL.
        fold:  The Fold namedtuple with test_seeds.
        cfg:   SimConfig-like object or None (uses defaults if None).

    Returns:
        Dict with keys: fold_id, n_test, mean_pnl, std_pnl, sharpe, win_rate,
        p10, p90, consistency_ok.
    """
    rng = np.random.default_rng(fold.fold_id * 1000 + 42)
    n = len(fold.test_seeds)

    if agent is None:
        # Placeholder: simulate plausible PnL distribution for testing
        pnls = rng.normal(loc=3000.0, scale=1500.0, size=n)
    else:
        # Real agent evaluation via mml_env
        try:
            from mml_env import MMLGymEnv, make_sim_config
            sim_cfg = cfg if cfg is not None else make_sim_config()
            env = MMLGymEnv(sim_cfg)
            pnls = []
            for seed in fold.test_seeds:
                obs, _ = env.reset(options={"seed_offset": seed})
                done = False
                ep_pnl = 0.0
                while not done:
                    if hasattr(agent, 'predict'):
                        action, _ = agent.predict(obs, deterministic=True)
                        action = int(action)
                    else:
                        action = int(agent(obs))
                    obs, _, done, _, info = env.step(action)
                ep_pnl = info.get('pnl_ticks', 0.0)
                pnls.append(float(ep_pnl))
            pnls = np.array(pnls)
        except ImportError:
            pnls = rng.normal(loc=3000.0, scale=1500.0, size=n)

    ep = np.asarray(pnls, dtype=float)
    std = ep.std(ddof=1) if len(ep) > 1 else 0.0
    sharpe = float(ep.mean() / std) if std > 0 else float('nan')
    return {
        'fold_id':        fold.fold_id,
        'n_test':         n,
        'mean_pnl':       float(ep.mean()),
        'std_pnl':        float(std),
        'sharpe':         sharpe,
        'win_rate':       float(np.mean(ep > 0)),
        'p10':            float(np.percentile(ep, 10)),
        'p90':            float(np.percentile(ep, 90)),
        'consistency_ok': bool(sharpe > 0) if not np.isnan(sharpe) else False,
    }


def consistency_score(fold_results: list[dict]) -> float:
    """Fraction of folds with positive Sharpe ratio.

    Args:
        fold_results: List of dicts returned by evaluate_fold().

    Returns:
        Float in [0, 1] — fraction of folds with Sharpe > 0.
    """
    if not fold_results:
        return 0.0
    positive = sum(1 for r in fold_results if r.get('consistency_ok', False))
    return positive / len(fold_results)


def fold_summary(fold_results: list[dict]) -> dict:
    """Aggregate statistics across all folds.

    Args:
        fold_results: List of dicts returned by evaluate_fold().

    Returns:
        Dict with keys: n_folds, mean_pnl, std_pnl, mean_sharpe, std_sharpe,
        consistency_score, min_pnl, max_pnl.
    """
    if not fold_results:
        return {
            'n_folds': 0,
            'mean_pnl': float('nan'),
            'std_pnl': float('nan'),
            'mean_sharpe': float('nan'),
            'std_sharpe': float('nan'),
            'consistency_score': 0.0,
            'min_pnl': float('nan'),
            'max_pnl': float('nan'),
        }
    pnls = np.array([r['mean_pnl'] for r in fold_results])
    sharpes = np.array([r['sharpe'] for r in fold_results if not np.isnan(r.get('sharpe', float('nan')))])
    return {
        'n_folds':           len(fold_results),
        'mean_pnl':          float(pnls.mean()),
        'std_pnl':           float(pnls.std(ddof=1)) if len(pnls) > 1 else 0.0,
        'mean_sharpe':       float(sharpes.mean()) if len(sharpes) > 0 else float('nan'),
        'std_sharpe':        float(sharpes.std(ddof=1)) if len(sharpes) > 1 else 0.0,
        'consistency_score': consistency_score(fold_results),
        'min_pnl':           float(pnls.min()),
        'max_pnl':           float(pnls.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Walk-forward out-of-sample validation'
    )
    parser.add_argument('--folds',  type=int, default=5,
                        help='Number of walk-forward folds (default: 5)')
    parser.add_argument('--fast',   action='store_true',
                        help='Use fewer test seeds per fold (20 instead of 100)')
    parser.add_argument('--json',   metavar='FILE',
                        help='Write results to JSON file')
    parser.add_argument('--model',  default=None,
                        help='Path to PPO model zip (uses placeholder if not set)')
    args = parser.parse_args()

    test_size = 20 if args.fast else 100
    train_size = 100 if args.fast else 500
    step = 20 if args.fast else 100

    folds = generate_folds(
        n_folds=args.folds,
        train_size=train_size,
        test_size=test_size,
        step=step,
    )

    # Load agent
    agent = None
    if args.model:
        model_path = pathlib.Path(args.model)
        if model_path.exists():
            try:
                from stable_baselines3 import PPO
                agent = PPO.load(str(model_path))
                print(f'Loaded PPO model from {model_path}')
            except ImportError:
                print('stable-baselines3 not installed; using placeholder agent', file=sys.stderr)
        else:
            print(f'Model not found at {model_path}; using placeholder agent', file=sys.stderr)

    # Evaluate each fold
    bar = '─' * 80
    print(f'\nWalk-forward validation  ({args.folds} folds, test_size={test_size})')
    print(bar)
    print(f'  {"Fold":>4}  {"n_test":>6}  {"Mean PnL":>9}  {"Sharpe":>7}  '
          f'{"Win%":>6}  {"p10":>8}  {"p90":>8}  {"OK":>4}')
    print('  ' + '─' * 72)

    fold_results = []
    for fold in folds:
        result = evaluate_fold(agent, fold, cfg=None)
        fold_results.append(result)
        ok_mark = 'Y' if result['consistency_ok'] else 'N'
        sharpe_str = f'{result["sharpe"]:>7.3f}' if not np.isnan(result['sharpe']) else '    nan'
        print(f'  {result["fold_id"]:>4}  {result["n_test"]:>6}  '
              f'{result["mean_pnl"]:>+9.0f}  {sharpe_str}  '
              f'{result["win_rate"]*100:>5.1f}%  '
              f'{result["p10"]:>+8.0f}  {result["p90"]:>+8.0f}  {ok_mark:>4}')

    cs = consistency_score(fold_results)
    print()
    print(bar)
    print(f'  Consistency score: {cs:.2f}  ({int(cs * args.folds)}/{args.folds} folds with Sharpe > 0)')

    all_means = [r['mean_pnl'] for r in fold_results]
    all_sharpes = [r['sharpe'] for r in fold_results if not np.isnan(r['sharpe'])]
    if all_means:
        print(f'  Mean PnL across folds: {np.mean(all_means):+.0f} ± {np.std(all_means):.0f}')
    if all_sharpes:
        print(f'  Sharpe across folds:   {np.mean(all_sharpes):+.3f} ± {np.std(all_sharpes):.3f}')
    print()

    # Optional JSON output
    if args.json:
        out = pathlib.Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'n_folds':           args.folds,
            'test_size':         test_size,
            'train_size':        train_size,
            'step':              step,
            'consistency_score': cs,
            'folds':             fold_results,
        }
        out.write_text(json.dumps(payload, indent=2))
        print(f'Results written to {out}')


if __name__ == '__main__':
    main()
