"""
Shared test fixtures.

All fixtures are SYNTHETIC and OFFLINE -- tests never touch yfinance, so they are
fast and deterministic. Where a `Portfolio` is needed we build one and inject the
return matrices directly, bypassing the network download in `Portfolio.build()`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskengine.data import Asset, Portfolio  # noqa: E402
from riskengine.data import returns as ret  # noqa: E402


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


@pytest.fixture
def gaussian_returns(rng) -> pd.Series:
    """5,000 IID normal daily returns, mean 0.0003, std 0.01 (known parameters)."""
    idx = pd.bdate_range("2005-01-03", periods=5000)
    return pd.Series(rng.normal(0.0003, 0.01, size=5000), index=idx, name="r")


@pytest.fixture
def synthetic_prices(rng) -> pd.DataFrame:
    """Correlated multi-asset price panel built from a known covariance matrix."""
    tickers = ["AAA", "BBB", "CCC", "BOND", "GOLD"]
    n, k = 4000, len(tickers)
    # Construct a positive-definite covariance with a clear factor structure.
    base = np.array([
        [4.0, 2.0, 1.5, -0.5, 0.2],
        [2.0, 4.5, 2.0, -0.6, 0.1],
        [1.5, 2.0, 5.0, -0.4, 0.3],
        [-0.5, -0.6, -0.4, 2.0, 0.4],
        [0.2, 0.1, 0.3, 0.4, 3.0],
    ]) * 1e-4
    mu = np.array([0.0004, 0.0003, 0.0002, 0.0001, 0.0002])
    L = np.linalg.cholesky(base)
    shocks = rng.standard_normal((n, k)) @ L.T + mu
    idx = pd.bdate_range("2005-01-03", periods=n)
    log_prices = pd.DataFrame(shocks, columns=tickers, index=idx).cumsum()
    return 100.0 * np.exp(log_prices)


@pytest.fixture
def synthetic_portfolio(synthetic_prices) -> Portfolio:
    """A built Portfolio with return matrices injected from synthetic prices
    (no network). Weights: equity-ish 60 / bond 25 / gold 15."""
    assets = [
        Asset("AAA", "Alpha", "Equity", 0.25),
        Asset("BBB", "Beta", "Equity", 0.20),
        Asset("CCC", "Gamma", "Equity", 0.15),
        Asset("BOND", "Treasury proxy", "Bond", 0.25),
        Asset("GOLD", "Gold proxy", "Commodity", 0.15),
    ]
    pf = Portfolio(assets=assets, name="Synthetic", history_start="2005-01-03")
    pf.prices = synthetic_prices
    pf.asset_log_returns = ret.log_returns(synthetic_prices)
    pf.asset_simple_returns = ret.simple_returns(synthetic_prices)
    pf.portfolio_returns = ret.portfolio_log_returns(pf.asset_simple_returns, pf.weights)
    pf.portfolio_returns.name = "portfolio_log_return"
    return pf
