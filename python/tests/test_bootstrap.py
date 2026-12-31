"""Unit tests for bootstrap.py helper functions."""
from __future__ import annotations

import sys
import pathlib
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from bootstrap import bootstrap_ci, permutation_test


class TestBootstrapCI:
    def test_returns_tuple_of_two(self):
        ep = list(range(1, 101))
        result = bootstrap_ci(ep, n_boot=200)
        assert len(result) == 2

    def test_lo_le_mean_le_hi(self):
        rng = np.random.default_rng(0)
        ep = rng.normal(loc=1000.0, scale=200.0, size=100).tolist()
        lo, hi = bootstrap_ci(ep, n_boot=500, alpha=0.05)
        mean = float(np.mean(ep))
        assert lo <= mean <= hi

    def test_ci_tighter_with_more_samples(self):
        rng = np.random.default_rng(1)
        small = rng.normal(loc=500.0, scale=100.0, size=20).tolist()
        large = rng.normal(loc=500.0, scale=100.0, size=200).tolist()
        lo_s, hi_s = bootstrap_ci(small, n_boot=500)
        lo_l, hi_l = bootstrap_ci(large, n_boot=500)
        # Larger sample should produce a narrower CI
        assert (hi_s - lo_s) > (hi_l - lo_l)

    def test_sharpe_stat_returns_floats(self):
        rng = np.random.default_rng(2)
        ep = rng.normal(loc=200.0, scale=50.0, size=100).tolist()
        lo, hi = bootstrap_ci(ep, n_boot=200, stat='sharpe')
        assert isinstance(lo, float)
        assert isinstance(hi, float)
        assert lo <= hi

    def test_lo_less_than_hi(self):
        rng = np.random.default_rng(3)
        ep = rng.normal(loc=0.0, scale=300.0, size=100).tolist()
        lo, hi = bootstrap_ci(ep, n_boot=300)
        assert lo < hi

    def test_alpha_affects_width(self):
        rng = np.random.default_rng(4)
        ep = rng.normal(loc=500.0, scale=200.0, size=100).tolist()
        lo_90, hi_90 = bootstrap_ci(ep, n_boot=500, alpha=0.10)
        lo_95, hi_95 = bootstrap_ci(ep, n_boot=500, alpha=0.05)
        # 95% CI should be wider than 90% CI
        assert (hi_95 - lo_95) >= (hi_90 - lo_90)


class TestPermutationTest:
    def test_returns_float_in_0_1(self):
        a = [1.0, 2.0, 3.0, 4.0, 5.0]
        b = [1.1, 2.1, 3.1, 4.1, 5.1]
        p = permutation_test(a, b, n_perm=200)
        assert isinstance(p, float)
        assert 0.0 <= p <= 1.0

    def test_p_small_when_distributions_different(self):
        rng = np.random.default_rng(5)
        a = rng.normal(loc=1000.0, scale=50.0, size=50).tolist()
        b = rng.normal(loc=0.0, scale=50.0, size=50).tolist()
        p = permutation_test(a, b, n_perm=2000)
        assert p < 0.05  # very different distributions → small p-value

    def test_p_large_when_distributions_identical(self):
        rng = np.random.default_rng(6)
        base = rng.normal(loc=500.0, scale=100.0, size=50).tolist()
        # Use the same data for both → p should be large (not significant)
        p = permutation_test(base, base, n_perm=500)
        assert p > 0.1

    def test_numpy_arrays_accepted(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([10.0, 11.0, 12.0])
        p = permutation_test(a, b, n_perm=200)
        assert 0.0 <= p <= 1.0
