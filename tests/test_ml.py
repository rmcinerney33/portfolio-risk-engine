"""
Tests for the ML volatility module: feature causality (NO lookahead), target
alignment, the naive baseline, and the ML-sigma -> valid-VaR integration.

All offline/synthetic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskengine.ml.features import (
    build_features,
    build_target,
    make_dataset,
    rolling_garch_sigma,
)
from riskengine.ml.vol_model import MLVolatilityForecaster, walk_forward_forecast
from riskengine.models.base import RiskInputs
from riskengine.models.parametric import ParametricVaR


@pytest.fixture
def returns() -> pd.Series:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2010-01-01", periods=600)
    return pd.Series(rng.normal(0, 0.01, size=600), index=idx, name="r")


# ----------------------------------------------------- NO-LOOKAHEAD (the big one)
def test_features_do_not_use_the_future(returns):
    """Changing FUTURE returns must not change a past row's features."""
    X1 = build_features(returns, include_garch=False)
    perturbed = returns.copy()
    perturbed.iloc[400:] += 0.05            # tamper only with the future
    X2 = build_features(perturbed, include_garch=False)
    t = returns.index[300]                   # a row well before the tampering
    pd.testing.assert_series_equal(X1.loc[t], X2.loc[t])


def test_garch_feature_is_causal(returns):
    s1 = rolling_garch_sigma(returns, window=120, refit_every=21)
    perturbed = returns.copy()
    perturbed.iloc[450:] += 0.05
    s2 = rolling_garch_sigma(perturbed, window=120, refit_every=21)
    common = s1.index[s1.index < returns.index[450]]
    # GARCH vol on days before the tampering is unchanged (params + recursion causal).
    np.testing.assert_allclose(s1.loc[common].to_numpy(), s2.loc[common].to_numpy(), rtol=1e-9)


# --------------------------------------------------------------- target alignment
def test_target_is_forward_realized_vol(returns):
    tgt = build_target(returns, horizon=5)
    t_pos = 100
    t = returns.index[t_pos]
    expected = np.sqrt(np.mean(returns.iloc[t_pos + 1:t_pos + 6].to_numpy() ** 2))
    assert tgt.loc[t, "rv_fwd"] == pytest.approx(expected, rel=1e-9)
    assert tgt.loc[t, "log_rv"] == pytest.approx(np.log(expected), rel=1e-9)


def test_last_rows_have_nan_target(returns):
    tgt = build_target(returns, horizon=5)
    assert tgt["rv_fwd"].iloc[-5:].isna().all()  # no future data for the last 5 days


def test_naive_baseline_equals_rolling_vol(returns):
    ds = make_dataset(returns, include_garch=False, train_end="2011-01-01", val_end="2011-06-01")
    np.testing.assert_allclose(ds.extra["naive_rvol20"].to_numpy(),
                               ds.X["rvol_20"].to_numpy(), rtol=1e-12)


def test_split_is_chronological(returns):
    ds = make_dataset(returns, include_garch=False, train_end="2011-01-01", val_end="2011-06-01")
    assert ds.train_idx.max() < ds.val_idx.min()
    assert ds.val_idx.max() < ds.test_idx.min()


# ------------------------------------------------------- model + integration
def test_model_predicts_positive_vol(returns):
    ds = make_dataset(returns, include_garch=False, train_end="2011-01-01", val_end="2011-06-01")
    fc = MLVolatilityForecaster().fit(*ds.split("train"))
    pred = fc.predict(ds.X.loc[ds.test_idx])
    assert (pred > 0).all()                  # exp(log-vol) is always positive
    assert pred.index.equals(ds.test_idx)


def test_walk_forward_is_out_of_sample(returns):
    ds = make_dataset(returns, include_garch=False, train_end="2011-01-01", val_end="2011-06-01")
    series = walk_forward_forecast(ds.X, ds.y, initial_train_end="2010-12-31")
    assert (series > 0).all()
    assert series.index.min() >= pd.Timestamp("2011-01-01")  # never predicts the seed year


def test_ml_vol_feeds_parametric_var(returns):
    # A constant ML sigma should produce the analytic normal VaR for that sigma.
    sigma = 0.02
    forecast = pd.Series(sigma, index=returns.index, name="ml_vol")
    model = ParametricVaR("normal", "ml", ml_forecast=forecast)
    est = model.estimate(RiskInputs(portfolio_returns=returns), confidence=0.99, horizon=1)
    assert model.name == "Parametric-ML-Vol"
    assert est.extra["sigma"] == pytest.approx(sigma)
    assert est.var > 0 and np.isfinite(est.var)


def test_ml_vol_method_requires_forecast(returns):
    model = ParametricVaR("normal", "ml")  # no forecast injected
    with pytest.raises(ValueError):
        model.estimate(RiskInputs(portfolio_returns=returns), confidence=0.99, horizon=1)
