"""Bootstrap resampling for strategy PnL confidence intervals and significance tests.

Functions:
  bootstrap_ci(episodes, n_boot=10000, alpha=0.05) → (lo, hi)  — percentile bootstrap CI
  bootstrap_sharpe_ci(episodes, n_boot=10000) → (lo, hi)
  permutation_test(ep_a, ep_b, stat='mean', n_perm=10000) → p_value
  compare_strategies(strats_dict, n_boot=5000) → DataFrame-like dict

Usage:
  python bootstrap.py --rl results/phase5_rl.json
  python bootstrap.py --rl results/phase5_rl.json --n-boot 5000 --alpha 0.05
"""
from __future__ import annotations
import argparse, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).parent.parent


def bootstrap_ci(episodes, n_boot=10000, alpha=0.05, stat='mean'):
    ep = np.asarray(episodes, dtype=float)
    rng = np.random.default_rng(0)
    if stat == 'mean':
        boot = rng.choice(ep, size=(n_boot, len(ep)), replace=True).mean(axis=1)
    elif stat == 'sharpe':
        def sharpe(x): std = x.std(ddof=1); return x.mean()/std if std > 0 else 0.0
        boot = np.array([sharpe(rng.choice(ep, size=len(ep), replace=True)) for _ in range(n_boot)])
    lo = float(np.percentile(boot, 100*alpha/2))
    hi = float(np.percentile(boot, 100*(1-alpha/2)))
    return lo, hi


def compare_strategies(strats_dict: dict, n_boot: int = 5000, alpha: float = 0.05) -> dict:
    """Compute bootstrap CIs and pairwise p-values for multiple strategies.

    Args:
        strats_dict: Mapping of strategy name → list of episode PnLs.
        n_boot:      Number of bootstrap replicates.
        alpha:       Significance level for CIs.

    Returns:
        Dict with 'ci' (name → (lo, hi)) and 'pvalues' ((nameA, nameB) → p_val).
    """
    names = list(strats_dict.keys())
    ci_map: dict = {}
    for name, ep in strats_dict.items():
        ci_map[name] = bootstrap_ci(ep, n_boot=n_boot, alpha=alpha, stat='mean')

    pval_map: dict = {}
    for i, a in enumerate(names):
        for b in names[i+1:]:
            p = permutation_test(strats_dict[a], strats_dict[b], stat='mean', n_perm=n_boot)
            pval_map[(a, b)] = p

    return {'ci': ci_map, 'pvalues': pval_map}


def permutation_test(ep_a, ep_b, stat='mean', n_perm=10000):
    a, b = np.asarray(ep_a, dtype=float), np.asarray(ep_b, dtype=float)
    rng = np.random.default_rng(42)
    combined = np.concatenate([a, b])
    n_a = len(a)
    if stat == 'mean':
        obs_stat = a.mean() - b.mean()
        boot_stats = np.array([
            (rng.permutation(combined)[:n_a]).mean() - (rng.permutation(combined)[n_a:]).mean()
            for _ in range(n_perm)
        ])
    p_val = float(np.mean(np.abs(boot_stats) >= abs(obs_stat)))
    return p_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rl', default=str(ROOT/'results'/'phase5_rl.json'))
    parser.add_argument('--n-boot', type=int, default=5000)
    parser.add_argument('--alpha', type=float, default=0.05)
    args = parser.parse_args()
    # load and print CI table
    p = pathlib.Path(args.rl)
    if not p.exists():
        print(f"ERROR: {p} not found", file=sys.stderr); sys.exit(1)
    data = json.loads(p.read_text())
    strats = data['strategies']
    bar = '─'*80
    print(f'\nBootstrap {int((1-args.alpha)*100)}% CI  (n_boot={args.n_boot})')
    print(bar)
    print(f'  {"Strategy":<24}  {"Mean":>8}  {"CI_lo":>8}  {"CI_hi":>8}  {"Sharpe_lo":>10}  {"Sharpe_hi":>10}')
    print('  '+'─'*76)
    for s in strats:
        ep = s.get('episodes_pnl', [])
        if not ep: continue
        lo, hi = bootstrap_ci(ep, args.n_boot, args.alpha, 'mean')
        slo, shi = bootstrap_ci(ep, args.n_boot, args.alpha, 'sharpe')
        mean = float(np.mean(ep))
        print(f'  {s["name"]:<24}  {mean:>+8.0f}  {lo:>+8.0f}  {hi:>+8.0f}  {slo:>+10.3f}  {shi:>+10.3f}')
    print()
    # pairwise p-values
    ppo = next((s for s in strats if 'ppo' in s['name'].lower()), None)
    if ppo and len(ppo.get('episodes_pnl',[])) > 0:
        print('Permutation tests (PPO vs each baseline):')
        for s in strats:
            if s is ppo: continue
            ep = s.get('episodes_pnl', [])
            if not ep: continue
            p_val = permutation_test(ppo['episodes_pnl'], ep, 'mean', args.n_boot)
            sig = '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            print(f'  PPO vs {s["name"]:<22}  p={p_val:.4f} {sig}')


if __name__ == '__main__':
    main()
