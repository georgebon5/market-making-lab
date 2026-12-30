"""Unit tests for analysis.py helper functions (kelly_fraction, sortino)."""
from __future__ import annotations

import math
import sys
import pathlib

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from analysis import kelly_fraction, sortino


class TestKellyFraction:
    def test_positive_mean_positive_variance(self):
        ep = np.array([100.0, 200.0, 150.0, 300.0, 50.0])
        k = kelly_fraction(ep)
        assert k > 0

    def test_negative_mean(self):
        ep = np.array([-100.0, -200.0, -150.0])
        k = kelly_fraction(ep)
        assert k < 0

    def test_zero_variance_returns_nan(self):
        ep = np.array([100.0, 100.0, 100.0])
        assert math.isnan(kelly_fraction(ep))

    def test_known_value(self):
        # mean=10, var=100 → kelly=0.1
        ep = np.array([0.0, 20.0])  # mean=10, var=(10^2+10^2)/1 = 200 with ddof=1
        k = kelly_fraction(ep)
        expected = 10.0 / (ep.var(ddof=1))
        assert k == pytest.approx(expected)

    def test_large_array(self, sample_pnl_positive):
        ep = np.array(sample_pnl_positive)
        k = kelly_fraction(ep)
        assert isinstance(k, float)
        assert not math.isnan(k)


class TestSortino:
    def test_all_positive_uses_fallback(self):
        ep = np.array([100.0, 200.0, 300.0])
        s = sortino(ep)
        assert s > 0

    def test_negative_mean(self, sample_pnl_all_negative):
        ep = np.array(sample_pnl_all_negative)
        s = sortino(ep)
        assert s < 0

    def test_mixed(self, sample_pnl_mixed):
        ep = np.array(sample_pnl_mixed)
        s = sortino(ep)
        assert isinstance(s, float)

    def test_sortino_vs_sharpe(self, sample_pnl_mixed):
        ep = np.array(sample_pnl_mixed)
        sharpe = ep.mean() / ep.std(ddof=1)
        s = sortino(ep)
        # Sortino penalises only negative returns, so |sortino| >= |sharpe| when skewed positive
        # (not guaranteed for mixed — just check both are finite)
        assert math.isfinite(s)
        assert math.isfinite(sharpe)
