"""
Return calculations.

Two return conventions appear throughout this project, and keeping them straight
matters for correctness:

* SIMPLE (arithmetic) return:   R_t = P_t / P_{t-1} - 1
* LOG (continuously-compounded): r_t = ln(P_t / P_{t-1}) = ln(1 + R_t)

Why we need both
----------------
- Simple returns aggregate cleanly *across assets*: a portfolio's simple return
  is the weighted average of its holdings' simple returns,
      R_p,t = sum_i w_i * R_i,t       (exact under daily rebalancing to weights w)
  Log returns do NOT have this property (the log of a sum is not the sum of logs).

- Log returns aggregate cleanly *across time*: r_{t1->t2} = sum of daily r_t.
  They are also the natural input for the parametric / GARCH models, which assume
  (approximately) normal or Student-t innovations -- log returns are closer to
  symmetric and are unbounded below, unlike simple returns which are floored at -1.

So the rule we follow:
  * Build the PORTFOLIO return series in SIMPLE space (weighted average), then
    convert the portfolio series to LOG space for the VaR models.
  * Model individual-asset covariances on LOG returns.

This is the standard, defensible convention used in production risk systems.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns R_t = P_t / P_{t-1} - 1. First row (NaN) dropped."""
    return prices.pct_change().dropna(how="all")


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns r_t = ln(P_t / P_{t-1}). First row (NaN) dropped."""
    return np.log(prices / prices.shift(1)).dropna(how="all")


def portfolio_simple_returns(
    asset_simple_returns: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """
    Portfolio simple return under the CONSTANT-WEIGHT (daily-rebalanced) assumption:

        R_p,t = sum_i w_i * R_i,t

    `weights` is aligned to the columns of `asset_simple_returns`, so column order
    cannot silently corrupt the calculation. Weights are assumed to sum to 1.
    """
    w = weights.reindex(asset_simple_returns.columns)
    if w.isna().any():
        missing = list(w.index[w.isna()])
        raise ValueError(f"No weight provided for assets: {missing}")
    # Matrix-vector product: each row (day) dotted with the weight vector.
    return asset_simple_returns.mul(w, axis=1).sum(axis=1)


def to_log(simple_return_series: pd.Series) -> pd.Series:
    """Convert a simple-return series to log returns: r = ln(1 + R)."""
    return np.log1p(simple_return_series)


def portfolio_log_returns(
    asset_simple_returns: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """
    Convenience wrapper: build the portfolio series in simple space (the correct
    space for cross-asset aggregation), then convert to log space (the space the
    VaR models consume).
    """
    return to_log(portfolio_simple_returns(asset_simple_returns, weights))


def annualize_vol(daily_returns: pd.Series | pd.DataFrame, periods_per_year: int = 252):
    """Annualized volatility = daily std * sqrt(252) (the sqrt-of-time scaling)."""
    return daily_returns.std() * np.sqrt(periods_per_year)


def annualize_return(daily_log_returns: pd.Series, periods_per_year: int = 252) -> float:
    """
    Annualized (geometric) return from a daily LOG-return series.
    Mean daily log return * 252 gives the annualized log return; expm1 converts
    it back to a simple annualized figure a human expects to read.
    """
    return float(np.expm1(daily_log_returns.mean() * periods_per_year))
