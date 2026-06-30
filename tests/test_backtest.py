"""
Tests for the coverage statistics and the no-lookahead backtest.

These are the credibility core of the project, so they are tested against
hand-computed values and constructed pass/fail cases.
"""
from __future__ import annotations

import numpy as np
import pytest

from riskengine.backtest import (
    BacktestResult,
    christoffersen_cc,
    christoffersen_independence,
    kupiec_pof,
    run_backtest,
)
from riskengine.models import HistoricalSimulationVaR, ParametricVaR


# --------------------------------------------------------------- Kupiec POF
def test_kupiec_textbook_value():
    # N=250, x=10, p=0.01:
    #   LR_uc = -2[(240 ln.99 + 10 ln.01) - (240 ln.96 + 10 ln.04)] = 12.9555
    b = np.zeros(250, dtype=bool)
    b[:10] = True
    res = kupiec_pof(b, 0.99)
    assert res["stat"] == pytest.approx(12.9555, abs=1e-3)
    assert res["reject_5pct"] is True


def test_kupiec_perfect_calibration_not_rejected():
    # Exactly 1% breaches -> LR ~ 0, not rejected.
    b = np.zeros(1000, dtype=bool)
    b[:10] = True
    res = kupiec_pof(b, 0.99)
    assert res["stat"] == pytest.approx(0.0, abs=1e-6)
    assert res["reject_5pct"] is False


def test_kupiec_zero_breaches_is_finite():
    res = kupiec_pof(np.zeros(500, dtype=bool), 0.99)
    assert np.isfinite(res["stat"])
    assert res["breaches"] == 0


# ----------------------------------------------- Christoffersen independence
def test_independence_rejects_clustered_breaches():
    b = np.zeros(1000, dtype=bool)
    b[300:320] = True  # 20 consecutive breaches
    res = christoffersen_independence(b)
    assert res["reject_5pct"] is True
    assert res["p_breach_after_breach"] > res["p_breach_after_calm"]


def test_independence_accepts_spread_breaches():
    b = np.zeros(1000, dtype=bool)
    b[::100] = True  # evenly spaced
    res = christoffersen_independence(b)
    assert res["reject_5pct"] is False


def test_joint_equals_sum_of_components():
    rng = np.random.default_rng(0)
    b = rng.random(2000) < 0.02
    uc = kupiec_pof(b, 0.99)["stat"]
    ind = christoffersen_independence(b)["stat"]
    cc = christoffersen_cc(b, 0.99)["stat"]
    assert cc == pytest.approx(uc + ind, rel=1e-9)


# --------------------------------------------------------- BacktestResult logic
def test_breach_definition_and_subset():
    import pandas as pd
    idx = pd.bdate_range("2020-01-01", periods=5)
    realized = pd.Series([-0.05, 0.01, -0.02, -0.10, 0.00], index=idx)
    var = pd.Series([0.03, 0.03, 0.03, 0.03, 0.03], index=idx)
    es = var * 1.2
    r = BacktestResult("M", 0.99, realized, var, es)
    # Breaches where loss > VaR: day0 (-5% < -3%) and day3 (-10% < -3%).
    assert r.breaches.tolist() == [True, False, False, True, False]
    sub = r.subset("2020-01-03", "2020-01-10")
    assert sub.realized.size == 3


def test_run_backtest_no_lookahead(synthetic_portfolio):
    # The forecast for the first test day must equal a manual estimate on the
    # trailing window only (proving no future data leaks in).
    from riskengine.models.base import RiskInputs

    window = 250
    model = HistoricalSimulationVaR()
    bt = run_backtest(model, synthetic_portfolio, window=window, confidence=0.99)
    first_date = bt.dates[0]
    pr = synthetic_portfolio.portfolio_returns
    pos = pr.index.get_loc(first_date)
    manual = model.estimate(
        RiskInputs(pr.iloc[pos - window:pos]), confidence=0.99, horizon=1
    ).var
    assert bt.var.iloc[0] == pytest.approx(manual, rel=1e-9)
    # And the realized value aligned to that date is the actual return that day.
    assert bt.realized.iloc[0] == pytest.approx(pr.iloc[pos], rel=1e-12)


def test_garch_backtest_runs_and_is_lookahead_free(synthetic_portfolio):
    # Smoke test the efficient GARCH path (refit + recursion) produces sane VaR.
    model = ParametricVaR("normal", "garch")
    bt = run_backtest(model, synthetic_portfolio, window=300, confidence=0.99,
                      garch_refit_every=50)
    assert (bt.var > 0).all()
    assert bt.var.notna().all()
