"""Shared pytest fixtures for the market-making-lab Python test suite."""
from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture()
def sample_pnl_positive() -> list[float]:
    rng = np.random.default_rng(42)
    return rng.normal(loc=500.0, scale=200.0, size=100).tolist()


@pytest.fixture()
def sample_pnl_mixed() -> list[float]:
    rng = np.random.default_rng(42)
    return rng.normal(loc=0.0, scale=300.0, size=100).tolist()


@pytest.fixture()
def sample_pnl_all_negative() -> list[float]:
    return [-100.0, -200.0, -50.0, -300.0, -150.0]


@pytest.fixture()
def sample_pnl_large() -> list[float]:
    """200 normally-distributed episode PnLs with positive mean."""
    rng = np.random.default_rng(99)
    return rng.normal(loc=3000.0, scale=1500.0, size=200).tolist()


@pytest.fixture()
def sample_regime_rows() -> list[dict]:
    """Minimal regime CSV rows for testing load_regime_csv-style consumers."""
    return [
        {"strategy": "PPO",        "regime": "Low-vol",  "pnl": 5000.0,  "vol_proxy": 0.5},
        {"strategy": "PPO",        "regime": "High-vol", "pnl": 3000.0,  "vol_proxy": 2.5},
        {"strategy": "FixedSpread","regime": "Low-vol",  "pnl": 2000.0,  "vol_proxy": 0.4},
        {"strategy": "FixedSpread","regime": "High-vol", "pnl": 1000.0,  "vol_proxy": 2.0},
    ]
