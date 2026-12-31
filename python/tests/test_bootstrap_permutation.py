"""Extended permutation test and bootstrap CI tests for bootstrap.py."""
from __future__ import annotations

import math
import sys
import pathlib

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from bootstrap import bootstrap_ci, permutation_test


class TestBootstrapCI:
    def test_lo_lt_mean_lt_hi(self, sample_pnl_positive):
        ep = sample_pnl_positive
        lo, hi = bootstrap_ci(ep, n_boot=200)
        mean = float(np.mean(ep))
        assert lo < mean < hi

    def test_sharpe_stat(self, sample_pnl_positive):
        ep = sample_pnl_positive
        lo, hi = bootstrap_ci(ep, n_boot=200, stat="sharpe")
        assert lo < hi
        assert lo > 0  # all positive episodes → sharpe always positive

    def test_narrower_ci_with_low_variance(self):
        ep_tight = np.random.default_rng(1).normal(1000, 10,  200).tolist()
        ep_wide  = np.random.default_rng(2).normal(1000, 500, 200).tolist()
        lo_t, hi_t = bootstrap_ci(ep_tight, n_boot=500)
        lo_w, hi_w = bootstrap_ci(ep_wide,  n_boot=500)
        assert (hi_t - lo_t) < (hi_w - lo_w)

    def test_alpha_affects_width(self, sample_pnl_mixed):
        ep = sample_pnl_mixed
        lo_narrow, hi_narrow = bootstrap_ci(ep, n_boot=200, alpha=0.01)
        lo_wide,   hi_wide   = bootstrap_ci(ep, n_boot=200, alpha=0.20)
        assert (hi_narrow - lo_narrow) > (hi_wide - lo_wide)

    def test_single_element_no_crash(self):
        lo, hi = bootstrap_ci([42.0], n_boot=50)
        assert lo == pytest.approx(42.0)
        assert hi == pytest.approx(42.0)


class TestPermutationTest:
    def test_identical_distributions_high_pval(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 1, 100)
        b = rng.normal(0, 1, 100)
        p = permutation_test(a.tolist(), b.tolist(), n_perm=500)
        assert 0.0 <= p <= 1.0
        # Same distribution → p-value should NOT be tiny
        assert p > 0.01

    def test_very_different_distributions_low_pval(self):
        rng = np.random.default_rng(42)
        a = rng.normal(10000, 100, 200)
        b = rng.normal(0,     100, 200)
        p = permutation_test(a.tolist(), b.tolist(), n_perm=500)
        # Very different means → p-value should be tiny
        assert p < 0.05

    def test_pval_in_zero_one(self, sample_pnl_positive, sample_pnl_large):
        p = permutation_test(sample_pnl_positive, sample_pnl_large, n_perm=200)
        assert 0.0 <= p <= 1.0

    def test_unequal_lengths(self):
        a = [1.0, 2.0, 3.0]
        b = [0.0, 1.0, 2.0, 3.0, 4.0]
        p = permutation_test(a, b, n_perm=100)
        assert 0.0 <= p <= 1.0
