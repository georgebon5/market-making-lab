"""Tests for walk_forward.fold_summary() aggregation."""
from __future__ import annotations

import math
import sys
import pathlib

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from walk_forward import fold_summary, generate_folds, consistency_score


class TestFoldSummary:
    def _make_results(self, mean_pnls: list[float], sharpes: list[float]) -> list[dict]:
        return [
            {
                "fold_id": i,
                "n_test": 100,
                "mean_pnl": m,
                "std_pnl": 500.0,
                "sharpe": s,
                "win_rate": 0.6,
                "p10": m - 1000,
                "p90": m + 1000,
                "consistency_ok": s > 0,
            }
            for i, (m, s) in enumerate(zip(mean_pnls, sharpes))
        ]

    def test_empty_returns_nan(self):
        result = fold_summary([])
        assert result["n_folds"] == 0
        assert math.isnan(result["mean_pnl"])

    def test_single_fold_std_is_zero(self):
        results = self._make_results([3000.0], [2.0])
        summary = fold_summary(results)
        assert summary["n_folds"] == 1
        assert summary["mean_pnl"] == pytest.approx(3000.0)
        assert summary["std_pnl"] == pytest.approx(0.0)

    def test_mean_pnl_across_folds(self):
        results = self._make_results([1000.0, 3000.0, 5000.0], [1.0, 2.0, 3.0])
        summary = fold_summary(results)
        assert summary["mean_pnl"] == pytest.approx(3000.0)

    def test_consistency_score_in_summary(self):
        results = self._make_results([1000.0, -500.0, 2000.0], [1.0, -0.5, 1.5])
        summary = fold_summary(results)
        assert summary["consistency_score"] == pytest.approx(2 / 3)

    def test_min_max_pnl(self):
        results = self._make_results([1000.0, 5000.0, -200.0], [1.0, 2.0, -0.5])
        summary = fold_summary(results)
        assert summary["min_pnl"] == pytest.approx(-200.0)
        assert summary["max_pnl"] == pytest.approx(5000.0)

    def test_nan_sharpe_excluded_from_mean(self):
        results = self._make_results([2000.0, 3000.0], [float("nan"), 2.0])
        summary = fold_summary(results)
        # Only the non-NaN sharpe (2.0) should be included
        assert not math.isnan(summary["mean_sharpe"])
        assert summary["mean_sharpe"] == pytest.approx(2.0)


class TestGenerateFoldsValidation:
    def test_no_overlap_between_train_and_test(self):
        folds = generate_folds(n_folds=3, train_size=50, test_size=20, step=50)
        for fold in folds:
            assert len(set(fold.train_seeds) & set(fold.test_seeds)) == 0

    def test_test_seeds_non_overlapping_across_folds(self):
        folds = generate_folds(n_folds=5, train_size=100, test_size=20, step=100)
        all_test: list[int] = []
        for fold in folds:
            all_test.extend(fold.test_seeds)
        assert len(all_test) == len(set(all_test))

    def test_fold_ids_sequential(self):
        folds = generate_folds(n_folds=4)
        assert [f.fold_id for f in folds] == [0, 1, 2, 3]
