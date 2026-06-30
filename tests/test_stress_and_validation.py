"""Tests for stress testing and the data-validation screen."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskengine.data.validation import Severity, clean_prices, validate_prices
from riskengine.stress import factor_shock_stress, historical_stress


# ----------------------------------------------------------------- stress tests
def test_historical_replay_arithmetic(synthetic_portfolio):
    pf = synthetic_portfolio
    start = str(pf.asset_simple_returns.index[100].date())
    end = str(pf.asset_simple_returns.index[120].date())
    res = historical_stress(pf, start, end, "window")
    # Recompute the constant-weight compounded return independently.
    R = pf.asset_simple_returns.loc[start:end]
    w = pf.weights.reindex(R.columns)
    expected = float((1 + R.mul(w, axis=1).sum(axis=1)).prod() - 1)
    assert res.portfolio_return == pytest.approx(expected, rel=1e-9)
    assert res.extra["max_drawdown"] <= 0


def test_factor_shock_signs_and_aggregation(synthetic_portfolio):
    pf = synthetic_portfolio
    # Build a market proxy correlated with the equity sleeve.
    market = pf.asset_simple_returns[["AAA", "BBB", "CCC"]].mean(axis=1)
    res = factor_shock_stress(pf, market, equity_shock=-0.15, rate_shock_bps=100,
                              durations={"Bond": 17.0, "Equity": 0.0, "Commodity": 0.0})
    # An equity crash + rate hike is a loss.
    assert res.portfolio_return < 0
    # The bond leg is hit by duration: -17 * 0.01 dominates BOND's stressed return.
    assert res.asset_returns["BOND"] < -0.10
    # Contributions sum to the portfolio return.
    assert res.contributions.sum() == pytest.approx(res.portfolio_return, rel=1e-9)


def test_factor_shock_bigger_rate_move_hurts_bonds_more(synthetic_portfolio):
    pf = synthetic_portfolio
    market = pf.asset_simple_returns[["AAA", "BBB", "CCC"]].mean(axis=1)
    mild = factor_shock_stress(pf, market, equity_shock=-0.15, rate_shock_bps=100)
    harsh = factor_shock_stress(pf, market, equity_shock=-0.15, rate_shock_bps=300)
    assert harsh.asset_returns["BOND"] < mild.asset_returns["BOND"]


# ------------------------------------------------------------------- validation
def _good_panel() -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    return pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, size=(300, 2)).cumsum(axis=0)),
                        columns=["A", "B"], index=idx)


def test_clean_panel_passes():
    report = validate_prices(_good_panel())
    assert not report.has_errors


def test_nonpositive_price_is_error():
    panel = _good_panel()
    panel.iloc[10, 0] = -5.0
    report = validate_prices(panel)
    assert report.has_errors
    assert any(i.code == "NONPOSITIVE_PRICE" for i in report.issues)


def test_stale_prices_flagged():
    panel = _good_panel()
    panel.iloc[50:60, 1] = panel.iloc[50, 1]  # 10 identical days
    report = validate_prices(panel)
    assert any(i.code == "STALE_PRICE" and i.severity is Severity.WARN for i in report.issues)


def test_extreme_move_flagged():
    panel = _good_panel()
    panel.iloc[100, 0] = panel.iloc[99, 0] * 2.0  # +100% one-day move
    report = validate_prices(panel)
    assert any(i.code == "EXTREME_MOVE" for i in report.issues)


def test_clean_prices_aligns_to_common_start():
    panel = _good_panel()
    panel.iloc[:30, 0] = np.nan  # asset A starts 30 days late
    cleaned = clean_prices(panel)
    assert cleaned.notna().all().all()
    assert cleaned.index[0] == panel.index[30]
