"""Tests for correlation.py."""
from __future__ import annotations

import math
import sys
import pathlib

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from correlation import pairwise_correlation, print_correlation_matrix


class TestPairwiseCorrelation:
    def test_self_correlation_is_one(self):
        ep = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = pairwise_correlation({"A": ep})
        assert result[("A", "A")] == pytest.approx(1.0)

    def test_perfectly_correlated(self):
        ep = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = pairwise_correlation({"A": ep, "B": ep * 2})
        assert result[("A", "B")] == pytest.approx(1.0)

    def test_perfectly_anticorrelated(self):
        ep = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = pairwise_correlation({"A": ep, "B": -ep})
        assert result[("A", "B")] == pytest.approx(-1.0)

    def test_independent_arrays_not_perfectly_correlated(self):
        # Independent RNG seeds produce uncorrelated series
        a = np.random.default_rng(1).normal(500, 200, 100)
        b = np.random.default_rng(2).normal(0,   300, 100)
        result = pairwise_correlation({"A": a, "B": b})
        assert abs(result[("A", "B")]) < 0.5

    def test_zero_std_returns_nan(self):
        ep = np.array([5.0, 5.0, 5.0])
        result = pairwise_correlation({"A": ep, "B": np.array([1.0, 2.0, 3.0])})
        assert math.isnan(result[("A", "B")])

    def test_empty_array_returns_nan(self):
        result = pairwise_correlation({"A": np.array([]), "B": np.array([1.0, 2.0])})
        assert math.isnan(result[("A", "B")])

    def test_symmetry(self):
        a = np.random.default_rng(1).normal(0, 1, 50)
        b = np.random.default_rng(2).normal(0, 1, 50)
        result = pairwise_correlation({"A": a, "B": b})
        assert result[("A", "B")] == pytest.approx(result[("B", "A")])

    def test_three_strategies(self):
        rng = np.random.default_rng(7)
        eps = {f"S{i}": rng.normal(0, 1, 50) for i in range(3)}
        result = pairwise_correlation(eps)
        assert len(result) == 9  # 3×3 matrix


class TestPrintCorrelationMatrix:
    def test_runs_without_error(self, capsys):
        eps = {
            "StratA": np.random.default_rng(1).normal(0, 1, 50),
            "StratB": np.random.default_rng(2).normal(0, 1, 50),
        }
        print_correlation_matrix(eps)
        out = capsys.readouterr().out
        assert "StratA" in out
        assert "StratB" in out

    def test_shows_diversifiable_heading(self, capsys):
        eps = {
            "StratA": np.random.default_rng(3).normal(0, 1, 50),
            "StratB": np.random.default_rng(4).normal(0, 1, 50),
        }
        print_correlation_matrix(eps)
        out = capsys.readouterr().out
        assert "diversifiable" in out

    def test_single_strategy_no_crash(self, capsys):
        eps = {"Solo": np.array([1.0, 2.0, 3.0])}
        print_correlation_matrix(eps)
        out = capsys.readouterr().out
        assert "Solo" in out
