"""Tests for compare_strategies() in bootstrap.py."""
from __future__ import annotations

import sys
import pathlib
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from bootstrap import compare_strategies


class TestCompareStrategies:
    def test_returns_dict_with_ci_and_pvalues(self):
        strats = {
            'A': [100.0, 200.0, 300.0, 150.0],
            'B': [50.0, 150.0, 200.0, 100.0],
        }
        result = compare_strategies(strats, n_boot=100)
        assert 'ci' in result
        assert 'pvalues' in result

    def test_ci_keys_match_strategy_names(self):
        strats = {'Alpha': [1.0, 2.0, 3.0], 'Beta': [4.0, 5.0, 6.0]}
        result = compare_strategies(strats, n_boot=100)
        assert set(result['ci'].keys()) == {'Alpha', 'Beta'}

    def test_pvalues_keys_are_pairs(self):
        strats = {'A': [1.0, 2.0], 'B': [3.0, 4.0], 'C': [5.0, 6.0]}
        result = compare_strategies(strats, n_boot=100)
        # With 3 strategies, there should be 3 pairwise comparisons
        assert len(result['pvalues']) == 3

    def test_single_strategy_no_pvalues(self):
        strats = {'OnlyOne': [1.0, 2.0, 3.0]}
        result = compare_strategies(strats, n_boot=100)
        assert len(result['pvalues']) == 0
        assert 'OnlyOne' in result['ci']

    def test_ci_values_are_tuples(self):
        strats = {'A': list(range(1, 51))}
        result = compare_strategies(strats, n_boot=200)
        lo, hi = result['ci']['A']
        assert isinstance(lo, float)
        assert isinstance(hi, float)
        assert lo <= hi

    def test_pvalues_in_0_1(self):
        rng = np.random.default_rng(42)
        strats = {
            'PPO':     rng.normal(loc=6000.0, scale=3000.0, size=50).tolist(),
            'InvSkew': rng.normal(loc=7000.0, scale=7000.0, size=50).tolist(),
        }
        result = compare_strategies(strats, n_boot=200)
        for p in result['pvalues'].values():
            assert 0.0 <= p <= 1.0
