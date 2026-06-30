"""Tests for return calculations and the simple-vs-log conventions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskengine.data import returns as ret


def test_log_and_simple_consistency():
    prices = pd.DataFrame({"X": [100.0, 110.0, 99.0, 99.0]})
    simple = ret.simple_returns(prices)["X"].to_numpy()
    log = ret.log_returns(prices)["X"].to_numpy()
    # r_log = ln(1 + r_simple) exactly.
    np.testing.assert_allclose(log, np.log1p(simple), rtol=1e-12)
    # Known first step: 100 -> 110 is +10% simple.
    assert simple[0] == pytest.approx(0.10)


def test_portfolio_simple_return_is_weighted_average():
    # Two assets, known returns; constant-weight portfolio return is the weighted mean.
    asset_simple = pd.DataFrame({"A": [0.02, -0.01], "B": [-0.01, 0.03]})
    w = pd.Series({"A": 0.6, "B": 0.4})
    port = ret.portfolio_simple_returns(asset_simple, w)
    np.testing.assert_allclose(port.to_numpy(),
                               [0.6 * 0.02 + 0.4 * -0.01, 0.6 * -0.01 + 0.4 * 0.03])


def test_portfolio_weighting_is_column_order_safe():
    asset_simple = pd.DataFrame({"A": [0.02], "B": [-0.01]})
    w_ordered = pd.Series({"A": 0.6, "B": 0.4})
    w_shuffled = pd.Series({"B": 0.4, "A": 0.6})  # same weights, different order
    a = ret.portfolio_simple_returns(asset_simple, w_ordered).iloc[0]
    b = ret.portfolio_simple_returns(asset_simple, w_shuffled).iloc[0]
    assert a == pytest.approx(b)


def test_missing_weight_raises():
    asset_simple = pd.DataFrame({"A": [0.01], "B": [0.02]})
    with pytest.raises(ValueError):
        ret.portfolio_simple_returns(asset_simple, pd.Series({"A": 1.0}))


def test_annualization():
    daily = pd.Series([0.001] * 252)
    # vol of a constant series is 0; annualized return ~ exp(0.001*252)-1.
    assert ret.annualize_vol(daily) == pytest.approx(0.0)
    assert ret.annualize_return(daily) == pytest.approx(np.expm1(0.001 * 252))
