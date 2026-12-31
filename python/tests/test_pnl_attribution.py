"""Tests for pnl_attribution.py helper functions."""
from __future__ import annotations

import sys
import pathlib

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from pnl_attribution import print_attribution_table, regime_attribution


class TestPrintAttributionTable:
    def _make_strats(self) -> list[dict]:
        return [
            {
                "name": "FixedSpread",
                "mean_pnl": 2713.0,
                "mean_spread_pnl": 2358.0,
                "mean_adv_selection": 3666.0,
                "mean_fee_pnl": 212.0,
            },
            {
                "name": "PPO",
                "mean_pnl": 4800.0,
                "mean_spread_pnl": float("nan"),
                "mean_adv_selection": float("nan"),
                "mean_fee_pnl": float("nan"),
            },
        ]

    def test_runs_without_error(self, capsys):
        print_attribution_table(self._make_strats())
        out = capsys.readouterr().out
        assert "FixedSpread" in out

    def test_nan_fields_shown_as_dash(self, capsys):
        print_attribution_table(self._make_strats())
        out = capsys.readouterr().out
        assert "—" in out

    def test_custom_title(self, capsys):
        print_attribution_table(self._make_strats(), title="Custom Title")
        out = capsys.readouterr().out
        assert "Custom Title" in out

    def test_empty_strats_no_crash(self, capsys):
        print_attribution_table([])
        out = capsys.readouterr().out
        assert "PnL Attribution" in out


class TestRegimeAttribution:
    def test_runs_without_error(self, capsys, sample_regime_rows):
        regime_attribution(sample_regime_rows)
        out = capsys.readouterr().out
        assert "PPO" in out
        assert "FixedSpread" in out

    def test_shows_all_regimes(self, capsys, sample_regime_rows):
        regime_attribution(sample_regime_rows)
        out = capsys.readouterr().out
        assert "Low-vol" in out
        assert "High-vol" in out

    def test_mean_pnl_values(self, capsys, sample_regime_rows):
        regime_attribution(sample_regime_rows)
        out = capsys.readouterr().out
        # PPO Low-vol mean = 5000, High-vol = 3000
        assert "5000" in out
        assert "3000" in out

    def test_missing_regime_shows_dash(self, capsys):
        # Strategy A has only Low-vol; strategy B has both — the A/High-vol cell is a dash
        rows = [
            {"strategy": "A", "regime": "Low-vol",  "pnl": 1000.0, "vol_proxy": 0.5},
            {"strategy": "B", "regime": "Low-vol",  "pnl": 800.0,  "vol_proxy": 0.4},
            {"strategy": "B", "regime": "High-vol", "pnl": 500.0,  "vol_proxy": 2.0},
        ]
        regime_attribution(rows)
        out = capsys.readouterr().out
        assert "—" in out
