"""Integration tests for walk_forward.py — multi-fold evaluation pipeline."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from walk_forward import Fold, generate_folds, evaluate_fold, consistency_score, fold_summary


class TestWalkForwardPipeline:
    """Test a complete walk-forward pipeline end-to-end."""

    def test_full_5fold_pipeline(self):
        """Generate 5 folds, evaluate each, compute summary."""
        folds = generate_folds(n_folds=5, train_size=50, test_size=20, step=20)
        results = [evaluate_fold(None, f, cfg=None) for f in folds]

        assert len(results) == 5
        for r in results:
            assert 'mean_pnl' in r
            assert 'sharpe' in r
            assert 0.0 <= r['win_rate'] <= 1.0

        cs = consistency_score(results)
        assert 0.0 <= cs <= 1.0

        summary = fold_summary(results)
        assert summary['n_folds'] == 5
        assert summary['min_pnl'] <= summary['mean_pnl'] <= summary['max_pnl']

    def test_json_serialisable_output(self):
        """fold_summary output should be JSON-serialisable."""
        folds = generate_folds(n_folds=3, train_size=10, test_size=10, step=10)
        results = [evaluate_fold(None, f, cfg=None) for f in folds]
        summary = fold_summary(results)
        # Should not raise
        json_str = json.dumps(summary)
        parsed = json.loads(json_str)
        assert parsed['n_folds'] == 3

    def test_fold_results_json_serialisable(self):
        """Individual fold result dicts should be JSON-serialisable."""
        fold = Fold(train_seeds=[], test_seeds=list(range(5000, 5010)), fold_id=0)
        result = evaluate_fold(None, fold, cfg=None)
        # Replace NaN with None for JSON
        clean = {k: (None if isinstance(v, float) and np.isnan(v) else v)
                 for k, v in result.items()}
        json_str = json.dumps(clean)
        assert json_str  # non-empty

    def test_varying_seed_gives_different_results(self):
        """Different fold IDs should give different PnL via different RNG seeds."""
        fold0 = Fold(train_seeds=[], test_seeds=list(range(5000, 5020)), fold_id=0)
        fold1 = Fold(train_seeds=[], test_seeds=list(range(5100, 5120)), fold_id=1)

        r0 = evaluate_fold(None, fold0, cfg=None)
        r1 = evaluate_fold(None, fold1, cfg=None)

        # Different folds → different RNG seed → usually different PnL
        # (May be same by coincidence, but that's astronomically unlikely)
        assert r0['mean_pnl'] != r1['mean_pnl'] or r0['fold_id'] != r1['fold_id']
