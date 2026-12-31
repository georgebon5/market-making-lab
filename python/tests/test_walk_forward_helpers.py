"""Additional tests for walk_forward.py focusing on fold generation edge cases."""
from __future__ import annotations

import sys
import pathlib
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from walk_forward import Fold, generate_folds, consistency_score


class TestGenerateFoldsEdgeCases:
    def test_base_seed_offset_applied(self):
        folds = generate_folds(n_folds=3, train_size=10, test_size=5, step=5, base_seed=100)
        # First fold train seeds should start at base_seed
        assert folds[0].train_seeds[0] == 100

    def test_train_seeds_are_contiguous_integers(self):
        folds = generate_folds(n_folds=2, train_size=10, test_size=5, step=10, base_seed=0)
        for fold in folds:
            seeds = fold.train_seeds
            diffs = [seeds[i+1] - seeds[i] for i in range(len(seeds)-1)]
            assert all(d == 1 for d in diffs)

    def test_test_seeds_are_contiguous_integers(self):
        folds = generate_folds(n_folds=3, train_size=10, test_size=5, step=5, base_seed=0)
        for fold in folds:
            seeds = fold.test_seeds
            diffs = [seeds[i+1] - seeds[i] for i in range(len(seeds)-1)]
            assert all(d == 1 for d in diffs)

    def test_test_seeds_start_from_pool_5000(self):
        folds = generate_folds(n_folds=2, train_size=10, test_size=5, step=5, base_seed=0)
        # Test seeds come from pool starting at 5000
        assert all(s >= 5000 for fold in folds for s in fold.test_seeds)

    def test_step_advances_train_window(self):
        folds = generate_folds(n_folds=3, train_size=10, test_size=5, step=10, base_seed=0)
        # Each fold's train starts 'step' ahead of previous
        assert folds[1].train_seeds[0] - folds[0].train_seeds[0] == 10
        assert folds[2].train_seeds[0] - folds[1].train_seeds[0] == 10

    def test_zero_folds_returns_empty_list(self):
        folds = generate_folds(n_folds=0, train_size=100, test_size=20, step=20)
        assert folds == []

    def test_large_n_folds(self):
        folds = generate_folds(n_folds=20, train_size=50, test_size=10, step=10)
        assert len(folds) == 20
        # Test seeds must still be non-overlapping
        all_test = [s for f in folds for s in f.test_seeds]
        assert len(all_test) == len(set(all_test))


class TestConsistencyScoreEdgeCases:
    def test_single_fold_ok(self):
        assert consistency_score([{'consistency_ok': True}]) == pytest.approx(1.0)

    def test_single_fold_not_ok(self):
        assert consistency_score([{'consistency_ok': False}]) == pytest.approx(0.0)

    def test_fractional_result(self):
        results = [{'consistency_ok': True}] * 3 + [{'consistency_ok': False}] * 7
        assert consistency_score(results) == pytest.approx(0.3)

    def test_missing_key_treated_as_false(self):
        # Dicts without 'consistency_ok' key should not crash
        results = [{'fold_id': 0}, {'fold_id': 1, 'consistency_ok': True}]
        score = consistency_score(results)
        # Only 1 of 2 has consistency_ok=True
        assert score == pytest.approx(0.5)
