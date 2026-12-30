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
