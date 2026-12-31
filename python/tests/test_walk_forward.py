"""Unit tests for walk_forward.py helper functions."""
from __future__ import annotations

import sys
import pathlib
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from walk_forward import Fold, generate_folds, evaluate_fold, consistency_score, fold_summary


class TestGenerateFolds:
    def test_returns_correct_number_of_folds(self):
        folds = generate_folds(n_folds=5, train_size=100, test_size=20, step=20)
        assert len(folds) == 5

    def test_folds_are_namedtuples(self):
        folds = generate_folds(n_folds=3, train_size=50, test_size=10, step=10)
        for fold in folds:
            assert isinstance(fold, Fold)
            assert hasattr(fold, 'train_seeds')
            assert hasattr(fold, 'test_seeds')
            assert hasattr(fold, 'fold_id')

    def test_train_seeds_correct_size(self):
        folds = generate_folds(n_folds=4, train_size=100, test_size=25, step=25)
        for fold in folds:
            assert len(fold.train_seeds) == 100

    def test_test_seeds_correct_size(self):
        folds = generate_folds(n_folds=4, train_size=100, test_size=25, step=25)
        for fold in folds:
            assert len(fold.test_seeds) == 25

    def test_test_seeds_non_overlapping(self):
        folds = generate_folds(n_folds=5, train_size=100, test_size=20, step=20)
        all_test_seeds: list[int] = []
        for fold in folds:
            all_test_seeds.extend(fold.test_seeds)
        # All test seeds should be unique (non-overlapping)
        assert len(all_test_seeds) == len(set(all_test_seeds))

    def test_fold_ids_sequential(self):
        folds = generate_folds(n_folds=3)
        assert [f.fold_id for f in folds] == [0, 1, 2]

    def test_one_fold(self):
        folds = generate_folds(n_folds=1, train_size=10, test_size=5, step=5)
        assert len(folds) == 1
        assert len(folds[0].test_seeds) == 5


class TestEvaluateFold:
    def test_returns_dict_with_required_keys(self):
        fold = Fold(train_seeds=list(range(10)), test_seeds=list(range(5000, 5010)), fold_id=0)
        result = evaluate_fold(None, fold, cfg=None)
        required_keys = {'fold_id', 'n_test', 'mean_pnl', 'std_pnl', 'sharpe',
                         'win_rate', 'p10', 'p90', 'consistency_ok'}
        assert required_keys.issubset(result.keys())

    def test_n_test_matches_fold(self):
        fold = Fold(train_seeds=list(range(10)), test_seeds=list(range(5000, 5015)), fold_id=0)
        result = evaluate_fold(None, fold, cfg=None)
        assert result['n_test'] == 15

    def test_win_rate_in_0_1(self):
        fold = Fold(train_seeds=[], test_seeds=list(range(5000, 5020)), fold_id=0)
        result = evaluate_fold(None, fold, cfg=None)
        assert 0.0 <= result['win_rate'] <= 1.0

    def test_p10_le_mean_le_p90(self):
        fold = Fold(train_seeds=[], test_seeds=list(range(5000, 5050)), fold_id=0)
        result = evaluate_fold(None, fold, cfg=None)
        assert result['p10'] <= result['mean_pnl'] <= result['p90']

    def test_consistency_ok_type(self):
        fold = Fold(train_seeds=[], test_seeds=list(range(5000, 5010)), fold_id=0)
        result = evaluate_fold(None, fold, cfg=None)
        assert isinstance(result['consistency_ok'], bool)


class TestConsistencyScore:
    def test_all_ok(self):
        results = [{'consistency_ok': True} for _ in range(5)]
        assert consistency_score(results) == pytest.approx(1.0)

    def test_none_ok(self):
        results = [{'consistency_ok': False} for _ in range(5)]
        assert consistency_score(results) == pytest.approx(0.0)

    def test_half_ok(self):
        results = [{'consistency_ok': True}, {'consistency_ok': False},
                   {'consistency_ok': True}, {'consistency_ok': False}]
        assert consistency_score(results) == pytest.approx(0.5)

    def test_empty_returns_zero(self):
        assert consistency_score([]) == pytest.approx(0.0)

    def test_known_input(self):
        results = [
            {'consistency_ok': True},
            {'consistency_ok': True},
            {'consistency_ok': True},
            {'consistency_ok': False},
            {'consistency_ok': False},
        ]
        assert consistency_score(results) == pytest.approx(0.6)


class TestFoldSummary:
    def test_empty_returns_nan_dict(self):
        result = fold_summary([])
        assert result['n_folds'] == 0
        import math
        assert math.isnan(result['mean_pnl'])

    def test_single_fold_returns_its_pnl(self):
        fold = Fold(train_seeds=[], test_seeds=list(range(5000, 5020)), fold_id=0)
        single = [evaluate_fold(None, fold, cfg=None)]
        summary = fold_summary(single)
        assert summary['n_folds'] == 1
        assert isinstance(summary['mean_pnl'], float)

    def test_min_le_mean_le_max(self):
        folds = generate_folds(n_folds=3, train_size=10, test_size=10, step=10)
        results = [evaluate_fold(None, f, cfg=None) for f in folds]
        s = fold_summary(results)
        assert s['min_pnl'] <= s['mean_pnl'] <= s['max_pnl']

    def test_consistency_score_matches_standalone(self):
        folds = generate_folds(n_folds=5, train_size=10, test_size=10, step=10)
        results = [evaluate_fold(None, f, cfg=None) for f in folds]
        s = fold_summary(results)
        assert s['consistency_score'] == pytest.approx(consistency_score(results))
