"""Extended tests for bootstrap.py — additional edge cases and robustness."""
from __future__ import annotations

import sys
import pathlib
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from bootstrap import bootstrap_ci, permutation_test


class TestBootstrapCIEdgeCases:
    def test_single_element_array(self):
        # With a single element, all bootstrap samples are identical
        ep = [42.0]
        lo, hi = bootstrap_ci(ep, n_boot=100)
        assert lo == pytest.approx(42.0)
        assert hi == pytest.approx(42.0)

    def test_deterministic_with_fixed_seed(self):
        rng = np.random.default_rng(7)
        ep = rng.normal(loc=1000.0, scale=200.0, size=50).tolist()
        lo1, hi1 = bootstrap_ci(ep, n_boot=200)
        lo2, hi2 = bootstrap_ci(ep, n_boot=200)
        # Same seed → same result
        assert lo1 == pytest.approx(lo2)
        assert hi1 == pytest.approx(hi2)

    def test_all_same_values_ci_is_point(self):
        ep = [100.0] * 20
        lo, hi = bootstrap_ci(ep, n_boot=200)
        assert lo == pytest.approx(100.0)
        assert hi == pytest.approx(100.0)

    def test_sharpe_ci_with_zero_mean(self):
        rng = np.random.default_rng(10)
        # symmetric around zero — Sharpe should straddle zero
        ep = rng.normal(loc=0.0, scale=100.0, size=100).tolist()
        lo, hi = bootstrap_ci(ep, n_boot=300, stat='sharpe')
        assert lo < hi  # CI is well-defined even if mean ~ 0
        assert lo < 0.5  # shouldn't be strongly positive


class TestPermutationTestEdgeCases:
    def test_identical_single_element(self):
        a = [5.0]
        b = [5.0]
        p = permutation_test(a, b, n_perm=50)
        assert 0.0 <= p <= 1.0

    def test_p_value_between_0_and_1_always(self):
        rng = np.random.default_rng(99)
        for _ in range(5):
            a = rng.normal(loc=100.0, scale=50.0, size=20).tolist()
            b = rng.normal(loc=200.0, scale=50.0, size=20).tolist()
            p = permutation_test(a, b, n_perm=200)
            assert 0.0 <= p <= 1.0

    def test_larger_sample_more_stable(self):
        rng = np.random.default_rng(55)
        a_big = rng.normal(loc=1000.0, scale=100.0, size=100).tolist()
        b_big = rng.normal(loc=0.0, scale=100.0, size=100).tolist()
        p = permutation_test(a_big, b_big, n_perm=1000)
        # Very different distributions with large samples → very small p
        assert p < 0.01
