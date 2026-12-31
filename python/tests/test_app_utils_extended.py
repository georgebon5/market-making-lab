"""Extended tests for app_utils.py — load_json_safe and episode statistics."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from app_utils import load_json_safe, episode_sharpe, episode_sortino, win_rate


class TestLoadJsonSafe:
    def test_missing_file_returns_none(self):
        result = load_json_safe("/tmp/nonexistent_safe_99999.json")
        assert result is None

    def test_valid_json_returns_data(self):
        payload = {"key": "value", "number": 42}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            tmp = f.name
        result = load_json_safe(tmp)
        assert isinstance(result, dict)
        assert result["number"] == 42

    def test_accepts_pathlib_path(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"x": 1}, f)
            tmp = pathlib.Path(f.name)
        result = load_json_safe(tmp)
        assert result is not None

    def test_accepts_str_path(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"x": 1}, f)
            tmp = f.name
        result = load_json_safe(str(tmp))
        assert result is not None


class TestEpisodeSharpeExtended:
    def test_negative_mean_gives_negative_sharpe(self):
        ep = [-100.0, -200.0, -50.0]
        s = episode_sharpe(ep)
        assert s < 0

    def test_large_sample_finite(self, sample_pnl_large):
        s = episode_sharpe(sample_pnl_large)
        assert isinstance(s, float)
        import math
        assert not math.isnan(s)
        assert not math.isinf(s)


class TestEpisodeSortinoExtended:
    def test_all_positive_no_neg(self):
        # All positive returns → downside_dev uses fallback dd=1
        ep = [100.0, 200.0, 300.0]
        s = episode_sortino(ep)
        # mean > 0, dd=1 → sortino = mean (all positive / 1)
        assert s > 0

    def test_large_sample_finite(self, sample_pnl_large):
        s = episode_sortino(sample_pnl_large)
        import math
        assert not math.isnan(s)
        assert not math.isinf(s)


class TestWinRateExtended:
    def test_single_positive(self):
        assert win_rate([1.0]) == pytest.approx(1.0)

    def test_single_negative(self):
        assert win_rate([-1.0]) == pytest.approx(0.0)

    def test_large_positive_mean(self, sample_pnl_positive):
        # With positive-mean distribution, win rate should be > 50%
        wr = win_rate(sample_pnl_positive)
        assert wr > 0.5
