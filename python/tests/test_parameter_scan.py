"""Tests for parameter_scan.py helper functions."""
from __future__ import annotations

import sys
import pathlib
import math

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from parameter_scan import print_scan_table, _hs_to_action, _HS_MAP


class TestHsToAction:
    def test_exact_match(self):
        for hs, idx in {2: 1, 3: 2, 5: 3, 8: 4, 12: 5, 20: 6, 30: 7}.items():
            assert _hs_to_action(hs) == idx

    def test_zero_returns_sit_out(self):
        # hs=0 maps exactly to action 0 (sit-out / cancel all)
        result = _hs_to_action(0)
        assert result == 0

    def test_large_value_returns_max(self):
        result = _hs_to_action(1000)
        assert result == 7

    def test_between_values(self):
        # Between 5 and 8 — should pick one of them
        result = _hs_to_action(6)
        assert result in (3, 4)


class TestPrintScanTable:
    def _make_rows(self, n: int = 3) -> list[dict]:
        return [
            {
                "half_spread": hs,
                "mean_pnl": float(hs * 100),
                "std_pnl": 500.0,
                "sharpe": float(hs * 100) / 500.0,
                "p10": float(hs * 50),
                "p90": float(hs * 200),
                "win_rate": 0.6,
            }
            for hs in [5, 10, 20][:n]
        ]

    def test_runs_without_error(self, capsys):
        rows = self._make_rows()
        print_scan_table(rows, ["half_spread"], "Test sweep")
        out = capsys.readouterr().out
        assert "Test sweep" in out

    def test_sorted_by_sharpe_descending(self, capsys):
        rows = self._make_rows(3)
        print_scan_table(rows, ["half_spread"], "Test")
        out = capsys.readouterr().out
        # Row with half_spread=20 has highest Sharpe → should appear first
        lines = [l for l in out.splitlines() if l.strip().startswith("1")]
        assert len(lines) == 1
        assert "20" in lines[0]

    def test_nan_sharpe_rows_sorted_last(self, capsys):
        rows = [
            {"half_spread": 5, "mean_pnl": 1000.0, "std_pnl": 0.0,
             "sharpe": float("nan"), "p10": 500.0, "p90": 1500.0, "win_rate": 0.7},
            {"half_spread": 10, "mean_pnl": 2000.0, "std_pnl": 500.0,
             "sharpe": 4.0, "p10": 1000.0, "p90": 3000.0, "win_rate": 0.8},
        ]
        print_scan_table(rows, ["half_spread"], "NaN test")
        out = capsys.readouterr().out
        # half_spread=10 should be rank 1
        lines = [l for l in out.splitlines() if l.strip().startswith("1")]
        assert "10" in lines[0]

    def test_empty_rows_no_crash(self, capsys):
        print_scan_table([], ["half_spread"], "Empty")
        out = capsys.readouterr().out
        assert "Empty" in out
