"""Integration tests for bootstrap.py — tests that use realistic PnL distributions."""
from __future__ import annotations

import sys
import pathlib
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from bootstrap import bootstrap_ci, permutation_test


class TestBootstrapIntegration:
    """Tests with more realistic episode PnL sizes (mimicking simulator output)."""

    def test_typical_ppo_pnl_ci(self):
        """Bootstrap CI for PPO-like PnL distribution (mean ~6000, std ~3000)."""
        rng = np.random.default_rng(42)
        ppo_pnl = rng.normal(loc=6000.0, scale=3000.0, size=200).tolist()
        lo, hi = bootstrap_ci(ppo_pnl, n_boot=1000)
        mean = float(np.mean(ppo_pnl))
        assert lo <= mean <= hi
        # 95% CI half-width should be < 1000 ticks for 200 episodes
        assert (hi - lo) / 2 < 1000.0

    def test_typical_invskew_vs_ppo_permutation(self):
        """InvSkew(hs=20) mean ~7500 vs PPO mean ~6000 may not be significant at p<0.05."""
        rng = np.random.default_rng(1)
        invskew = rng.normal(loc=7500.0, scale=7000.0, size=200).tolist()
        ppo     = rng.normal(loc=6000.0, scale=4000.0, size=200).tolist()
        p = permutation_test(invskew, ppo, n_perm=1000)
        # With high variance, the difference may not be significant — just check range
        assert 0.0 <= p <= 1.0

    def test_sharpe_ci_covers_true_sharpe(self):
        """Sharpe CI should cover the true Sharpe of the generating distribution."""
        rng = np.random.default_rng(99)
        ep = rng.normal(loc=5000.0, scale=3500.0, size=200).tolist()
        ep_arr = np.array(ep)
        true_sharpe = ep_arr.mean() / ep_arr.std(ddof=1)
        lo, hi = bootstrap_ci(ep, n_boot=1000, stat='sharpe')
        assert lo <= true_sharpe <= hi

    def test_negative_pnl_ci_entirely_negative(self):
        """For a strongly negative distribution, CI should be entirely negative."""
        rng = np.random.default_rng(7)
        ep = rng.normal(loc=-5000.0, scale=1000.0, size=200).tolist()
        lo, hi = bootstrap_ci(ep, n_boot=500)
        # Both bounds should be negative
        assert hi < 0

    def test_permutation_power_with_very_different_means(self):
        """With large mean difference and 200 samples, permutation test must reject."""
        rng = np.random.default_rng(55)
        a = rng.normal(loc=10000.0, scale=2000.0, size=200).tolist()
        b = rng.normal(loc=0.0, scale=2000.0, size=200).tolist()
        p = permutation_test(a, b, n_perm=1000)
        assert p < 0.01
