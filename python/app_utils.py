"""Shared utilities for the Streamlit dashboard (app.py).

Keeps data constants, colour helpers, and the Plotly theme in one place
so app.py stays focused on layout and rendering logic.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).parent.parent

RESULTS_DIR = ROOT / "results"

# ── Colour palette (matches seaborn v0.12 defaults for consistency) ───────────
PALETTE: dict[str, str] = {
    "blue":   "#4C72B0",
    "orange": "#DD8452",
    "green":  "#2ca02c",
    "red":    "#C44E52",
    "purple": "#8172B2",
    "teal":   "#0d9488",
    "sky":    "#0ea5e9",
    "gray":   "#94a3b8",
}

# ── Plotly layout defaults ────────────────────────────────────────────────────
PLOTLY_THEME: dict[str, Any] = dict(
    template="simple_white",
    font=dict(family="Inter, sans-serif", size=13),
    margin=dict(t=50, b=30, l=10, r=10),
)


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a hex colour string to an ``rgba(r,g,b,a)`` CSS string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def load_json_safe(path: pathlib.Path | str) -> dict | None:
    """Return parsed JSON or None if the file is missing."""
    p = pathlib.Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def episode_sharpe(episodes: list[float] | np.ndarray) -> float:
    """Episode-level Sharpe-like ratio: mean / std (not annualised)."""
    ep = np.asarray(episodes, dtype=float)
    std = ep.std(ddof=1)
    return float(ep.mean() / std) if std > 0 else float("nan")


def episode_sortino(episodes: list[float] | np.ndarray) -> float:
    """Sortino ratio: mean / downside deviation."""
    ep  = np.asarray(episodes, dtype=float)
    neg = ep[ep < 0]
    dd  = float(np.sqrt(np.mean(neg ** 2))) if len(neg) > 0 else 1.0
    return float(ep.mean() / dd) if dd > 0 else float("nan")


def percentile_summary(episodes: list[float] | np.ndarray) -> dict[str, float]:
    """Return a dict of p5/p10/p25/p50/p75/p90/p95."""
    ep = np.asarray(episodes, dtype=float)
    return {f"p{p}": float(np.percentile(ep, p)) for p in (5, 10, 25, 50, 75, 90, 95)}


def win_rate(episodes: list[float] | np.ndarray) -> float:
    """Fraction of episodes with positive final PnL."""
    ep = np.asarray(episodes, dtype=float)
    return float(np.mean(ep > 0))


def max_drawdown_from_pnl(pnl_series: list[float] | np.ndarray) -> float:
    """Peak-to-trough drawdown of a cumulative PnL series."""
    ep = np.asarray(pnl_series, dtype=float)
    running_max = np.maximum.accumulate(ep)
    return float(np.max(running_max - ep))


def kelly_fraction(episodes: list[float] | np.ndarray) -> float:
    """Full Kelly criterion (episode-level): mean / variance.

    Returns the fraction of bankroll to risk per episode under the Kelly
    criterion. Not annualised; suitable for comparing strategies.
    Returns NaN if variance is zero.
    """
    ep = np.asarray(episodes, dtype=float)
    var = ep.var(ddof=1)
    return float(ep.mean() / var) if var > 0 else float("nan")


def load_stress_json(path: pathlib.Path | str) -> dict | None:
    """Load stress-test results from a JSON file produced by stress_test.py --json.

    Returns the parsed dict on success, or None if the file does not exist.
    The expected top-level keys are ``scenarios`` (list of dicts) and
    optionally ``n_episodes``.
    """
    p = pathlib.Path(path)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    return data if isinstance(data, dict) else None


def load_regime_csv(path: pathlib.Path | str) -> list[dict] | None:
    """Load per-episode regime assignments from a CSV file produced by regime_analysis.py --csv.

    Returns a list of row dicts with keys ``strategy``, ``regime``, ``pnl``,
    and ``vol_proxy``, or None if the file does not exist.
    """
    import csv
    p = pathlib.Path(path)
    if not p.exists():
        return None
    try:
        with p.open(newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        # Coerce numeric fields
        for row in rows:
            for key in ("pnl", "vol_proxy"):
                if key in row:
                    try:
                        row[key] = float(row[key])
                    except (ValueError, TypeError):
                        pass
        return rows
    except (OSError, csv.Error):
        return None
