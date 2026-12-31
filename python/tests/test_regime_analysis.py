"""Unit tests for regime_analysis.py helper functions."""
from __future__ import annotations

import sys
import pathlib
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from regime_analysis import episode_metrics


# ── episode_metrics ──────────────────────────────────────────────────────────

class TestEpisodeMetrics:
    def test_returns_required_keys(self):
        ep = np.array([100.0, 200.0, 300.0, -50.0])
        result = episode_metrics(ep)
        expected_keys = {"n", "mean", "std", "sharpe", "sortino", "win_pct", "p10", "p90", "median"}
        assert expected_keys.issubset(result.keys())

    def test_n_matches_array_length(self):
        ep = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = episode_metrics(ep)
        assert result["n"] == 5.0

    def test_mean_correct(self):
        ep = np.array([10.0, 20.0, 30.0])
        result = episode_metrics(ep)
        assert result["mean"] == pytest.approx(20.0)

    def test_sharpe_positive_for_positive_mean(self):
        ep = np.array([100.0, 200.0, 150.0, 120.0])
        result = episode_metrics(ep)
        assert result["sharpe"] > 0

    def test_sharpe_nan_for_single_element(self):
        ep = np.array([42.0])
        result = episode_metrics(ep)
        import math
        assert math.isnan(result["sharpe"])

    def test_win_pct_range(self):
        ep = np.array([100.0, -50.0, 200.0, -10.0])
        result = episode_metrics(ep)
        assert 0.0 <= result["win_pct"] <= 100.0

    def test_win_pct_all_positive(self):
        ep = np.array([10.0, 20.0, 30.0])
        result = episode_metrics(ep)
        assert result["win_pct"] == pytest.approx(100.0)

    def test_p10_le_median_le_p90(self):
        ep = np.array(list(range(1, 101)), dtype=float)
        result = episode_metrics(ep)
        assert result["p10"] <= result["median"] <= result["p90"]

    def test_all_negative_sharpe_negative(self):
        ep = np.array([-100.0, -200.0, -50.0, -300.0])
        result = episode_metrics(ep)
        assert result["sharpe"] < 0


# ── assign_regime ─────────────────────────────────────────────────────────────

def _make_assign_regime_3():
    """Return an assign_regime closure with 3 regimes."""
    import numpy as np
    all_vols = np.arange(0.0, 10.0, 0.1)
    boundaries = [
        float(np.percentile(all_vols, 33.3)),
        float(np.percentile(all_vols, 66.7)),
    ]

    def _fn(v: float) -> int:
        for i, b in enumerate(boundaries):
            if v <= b:
                return i
        return len(boundaries)

    return _fn, boundaries


class TestAssignRegime:
    def test_returns_int(self):
        fn, _ = _make_assign_regime_3()
        assert isinstance(fn(1.0), int)

    def test_low_value_regime_0(self):
        fn, boundaries = _make_assign_regime_3()
        # Very low vol → regime 0
        assert fn(0.0) == 0

    def test_high_value_last_regime(self):
        fn, boundaries = _make_assign_regime_3()
        # Very high vol → regime 2
        assert fn(1000.0) == 2

    def test_boundary_value_in_lower_regime(self):
        fn, boundaries = _make_assign_regime_3()
        # Exactly at first boundary → regime 0
        assert fn(boundaries[0]) == 0

    def test_boundary_crossover(self):
        fn, boundaries = _make_assign_regime_3()
        low_regime  = fn(boundaries[0])
        high_regime = fn(boundaries[0] + 0.001)
        # Just above first boundary should be in a higher regime
        assert high_regime >= low_regime

    def test_regime_indices_ordered(self):
        fn, boundaries = _make_assign_regime_3()
        # Values spread across the full range should produce non-decreasing regimes
        values = [0.0, boundaries[0], boundaries[0] + 0.1, boundaries[1], boundaries[1] + 0.1, 1000.0]
        regimes = [fn(v) for v in values]
        assert regimes == sorted(regimes)
