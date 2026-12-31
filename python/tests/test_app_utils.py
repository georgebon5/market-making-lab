"""Unit tests for app_utils.py helper functions."""
from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from app_utils import (
    episode_sharpe,
    episode_sortino,
    percentile_summary,
    win_rate,
    max_drawdown_from_pnl,
    hex_to_rgba,
    load_stress_json,
    load_regime_csv,
    kelly_fraction,
)


class TestEpisodeSharpe:
    def test_positive_mean(self, sample_pnl_positive):
        s = episode_sharpe(sample_pnl_positive)
        assert s > 0

    def test_zero_std_returns_nan(self):
        assert math.isnan(episode_sharpe([5.0, 5.0, 5.0]))

    def test_numpy_input(self):
        ep = np.array([1.0, 2.0, 3.0, 4.0])
        s = episode_sharpe(ep)
        assert isinstance(s, float)
        assert s > 0

    def test_symmetry(self, sample_pnl_mixed):
        s = episode_sharpe(sample_pnl_mixed)
        assert isinstance(s, float)


class TestEpisodeSortino:
    def test_all_positive_uses_fallback_dd(self, sample_pnl_positive):
        s = episode_sortino(sample_pnl_positive)
        assert s > 0

    def test_negative_mean(self, sample_pnl_all_negative):
        s = episode_sortino(sample_pnl_all_negative)
        assert s < 0

    def test_mixed(self, sample_pnl_mixed):
        s = episode_sortino(sample_pnl_mixed)
        assert isinstance(s, float)


class TestPercentileSummary:
    def test_keys(self):
        result = percentile_summary([1.0, 2.0, 3.0, 4.0, 5.0])
        assert set(result.keys()) == {"p5", "p10", "p25", "p50", "p75", "p90", "p95"}

    def test_monotone(self, sample_pnl_mixed):
        ps = percentile_summary(sample_pnl_mixed)
        vals = [ps[f"p{p}"] for p in (5, 10, 25, 50, 75, 90, 95)]
        assert all(a <= b for a, b in zip(vals, vals[1:]))

    def test_single_element(self):
        ps = percentile_summary([42.0])
        assert all(v == 42.0 for v in ps.values())


class TestWinRate:
    def test_all_positive(self):
        assert win_rate([1.0, 2.0, 3.0]) == pytest.approx(1.0)

    def test_all_negative(self):
        assert win_rate([-1.0, -2.0, -3.0]) == pytest.approx(0.0)

    def test_half_positive(self):
        assert win_rate([1.0, -1.0]) == pytest.approx(0.5)

    def test_zero_excluded(self):
        assert win_rate([0.0, 0.0]) == pytest.approx(0.0)

    def test_numpy_input(self):
        ep = np.array([10.0, -5.0, 20.0])
        assert win_rate(ep) == pytest.approx(2 / 3)


class TestMaxDrawdownFromPnl:
    def test_monotone_up_no_drawdown(self):
        assert max_drawdown_from_pnl([1.0, 2.0, 3.0, 4.0]) == pytest.approx(0.0)

    def test_simple_drawdown(self):
        # peak at 10, trough at 5 → drawdown = 5
        dd = max_drawdown_from_pnl([0.0, 10.0, 5.0, 8.0])
        assert dd == pytest.approx(5.0)

    def test_monotone_down(self):
        dd = max_drawdown_from_pnl([10.0, 5.0, 0.0])
        assert dd == pytest.approx(10.0)

    def test_single_element(self):
        assert max_drawdown_from_pnl([42.0]) == pytest.approx(0.0)


class TestHexToRgba:
    def test_black(self):
        assert hex_to_rgba("#000000", 1.0) == "rgba(0,0,0,1.0)"

    def test_white(self):
        assert hex_to_rgba("#ffffff", 0.5) == "rgba(255,255,255,0.5)"

    def test_no_hash(self):
        result = hex_to_rgba("4C72B0", 1.0)
        assert result.startswith("rgba(")


class TestKellyFraction:
    def test_positive_mean_gives_positive_kelly(self):
        ep = [100.0, 200.0, 150.0, 120.0, 180.0]
        k = kelly_fraction(ep)
        assert k > 0

    def test_negative_mean_gives_negative_kelly(self):
        ep = [-100.0, -200.0, -50.0]
        k = kelly_fraction(ep)
        assert k < 0

    def test_zero_variance_returns_nan(self):
        import math
        ep = [42.0, 42.0, 42.0]
        k = kelly_fraction(ep)
        assert math.isnan(k)

    def test_numpy_input(self):
        import numpy as np
        ep = np.array([100.0, 200.0, 300.0])
        k = kelly_fraction(ep)
        assert isinstance(k, float)


class TestLoadStressJson:
    def test_missing_file_returns_none(self):
        result = load_stress_json("/tmp/nonexistent_stress_12345.json")
        assert result is None

    def test_valid_json_returns_dict(self):
        payload = {"n_episodes": 100, "scenarios": {}}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            tmp = f.name
        result = load_stress_json(tmp)
        assert isinstance(result, dict)
        assert result["n_episodes"] == 100

    def test_malformed_json_returns_none(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("not valid json {{")
            tmp = f.name
        result = load_stress_json(tmp)
        assert result is None

    def test_non_dict_returns_none(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump([1, 2, 3], f)
            tmp = f.name
        result = load_stress_json(tmp)
        assert result is None


class TestLoadRegimeCsv:
    def test_missing_file_returns_none(self):
        result = load_regime_csv("/tmp/nonexistent_regime_12345.csv")
        assert result is None

    def test_valid_csv_returns_list(self):
        import csv
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["strategy", "regime", "pnl", "vol_proxy"])
            writer.writeheader()
            writer.writerow({"strategy": "PPO", "regime": "Low-vol", "pnl": "1234.5", "vol_proxy": "0.5"})
            tmp = f.name
        result = load_regime_csv(tmp)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["strategy"] == "PPO"

    def test_numeric_coercion(self):
        import csv
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["strategy", "regime", "pnl", "vol_proxy"])
            writer.writeheader()
            writer.writerow({"strategy": "X", "regime": "High-vol", "pnl": "999.0", "vol_proxy": "2.5"})
            tmp = f.name
        result = load_regime_csv(tmp)
        assert isinstance(result[0]["pnl"], float)
        assert isinstance(result[0]["vol_proxy"], float)

    def test_empty_csv_returns_empty_list(self):
        import csv
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["strategy", "regime", "pnl", "vol_proxy"])
            writer.writeheader()
            tmp = f.name
        result = load_regime_csv(tmp)
        assert result == []
