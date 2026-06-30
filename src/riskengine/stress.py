"""
Phase 4: stress testing.

VaR/ES answer "how bad is a normal-ish bad day?". Stress tests answer the
different and arguably more important question: "how bad is a *specific named
disaster*?" -- a question a 1-day statistical quantile cannot speak to, because a
crisis is a multi-week path, not a single draw.

Two complementary kinds:

1. HISTORICAL REPLAY. Take the ACTUAL daily asset returns from a real crisis window
   (2008 GFC, COVID crash, 2022 rate selloff) and run them through TODAY's weights.
   "If Sep-Nov 2008 happened again to the portfolio I hold now, I would have lost X%."
   Path-aware: we report cumulative loss, max drawdown, and the worst single day.

2. FACTOR SHOCK (hypothetical). Specify shocks to risk FACTORS -- an equity-market
   drawdown and an interest-rate move -- and map them to each asset:
       stressed_return_i = beta_i * equity_shock  -  duration_class(i) * rate_shock
   Equity-market betas are estimated from data (regression on SPY); the rate leg
   uses key-rate DURATION by asset class (a +100bps move hits a 17-duration bond
   for ~ -17%). This is NOT a historical replay -- it can express a scenario that
   never happened, e.g. equities AND long bonds falling together, which is exactly
   where the bond sleeve's usual diversification breaks down.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Named historical crisis windows (peak-to-trough where natural).
HISTORICAL_SCENARIOS: dict[str, tuple[str, str]] = {
    "2008 GFC (Sep-Nov)": ("2008-09-01", "2008-11-30"),
    "COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 rate/inflation selloff": ("2022-01-03", "2022-10-14"),
}

# Default key-rate durations by asset class for the rate leg of a factor shock.
# TLT's effective duration is ~17; equities/gold are treated as rate-neutral in the
# STRUCTURAL scenario (their rate exposure, such as it is, flows through the equity
# leg). These are explicit, editable assumptions -- flagged in the README.
DEFAULT_DURATIONS: dict[str, float] = {"Bond": 17.0, "Equity": 0.0, "Commodity": 0.0}


@dataclass
class StressResult:
    name: str
    kind: str                       # "historical" | "factor"
    portfolio_return: float         # total scenario return (negative = loss)
    asset_returns: pd.Series        # per-asset scenario return
    contributions: pd.Series        # w_i * asset_return_i (sums ~ portfolio_return)
    extra: dict = field(default_factory=dict)

    @property
    def loss(self) -> float:
        """Loss as a positive number (0 if the scenario is a gain)."""
        return max(-self.portfolio_return, 0.0)


# =============================================================================
# 1. Historical replay
# =============================================================================
def historical_stress(pf, start: str, end: str, name: str | None = None) -> StressResult:
    """Apply the realized asset returns over [start, end] to current weights."""
    name = name or f"{start}..{end}"
    R = pf.asset_simple_returns.loc[start:end]
    if R.empty:
        raise ValueError(f"No return data in window {start}..{end}.")
    w = pf.weights.reindex(R.columns)

    # Daily constant-weight portfolio return, then compound over the window.
    port_daily = R.mul(w, axis=1).sum(axis=1)
    cum_path = (1.0 + port_daily).cumprod()
    total = float(cum_path.iloc[-1] - 1.0)

    # Path statistics.
    running_max = cum_path.cummax()
    drawdown = cum_path / running_max - 1.0
    max_dd = float(drawdown.min())
    worst_day = float(port_daily.min())
    worst_day_date = port_daily.idxmin()

    # Per-asset cumulative return and (approximate) contribution to portfolio loss.
    asset_cum = (1.0 + R).prod() - 1.0
    contributions = (w * asset_cum).rename("contribution")

    return StressResult(
        name=name,
        kind="historical",
        portfolio_return=total,
        asset_returns=asset_cum.rename("scenario_return"),
        contributions=contributions,
        extra={
            "start": str(R.index.min().date()),
            "end": str(R.index.max().date()),
            "n_days": int(R.shape[0]),
            "max_drawdown": max_dd,
            "worst_day": worst_day,
            "worst_day_date": str(pd.Timestamp(worst_day_date).date()),
            "cum_path": cum_path,
        },
    )


# =============================================================================
# 2. Factor shock
# =============================================================================
def estimate_market_betas(pf, market_returns: pd.Series) -> pd.Series:
    """Single-factor beta of each asset to the market (simple-return regression
    slope = cov(asset, market) / var(market))."""
    R = pf.asset_simple_returns
    mkt = market_returns.reindex(R.index).dropna()
    R = R.reindex(mkt.index)
    var_m = float(mkt.var())
    betas = {c: float(R[c].cov(mkt) / var_m) for c in R.columns}
    return pd.Series(betas, name="beta")


def factor_shock_stress(
    pf,
    market_returns: pd.Series,
    equity_shock: float = -0.15,
    rate_shock_bps: float = 100.0,
    durations: dict[str, float] | None = None,
    name: str = "Rate shock + equity drawdown",
) -> StressResult:
    """
    Structural factor shock. `market_returns` is the equity factor (e.g. SPY simple
    returns) used to estimate market betas. equity_shock is a simple return
    (-0.15 = -15%); rate_shock_bps is the parallel rate move (+100 = +100bps).
    """
    durations = durations or DEFAULT_DURATIONS
    betas = estimate_market_betas(pf, market_returns)
    rate_move = rate_shock_bps / 1e4  # bps -> decimal (100bps -> 0.01)

    class_by_ticker = {a.ticker: a.asset_class for a in pf.assets}
    stressed = {}
    for t in pf.tickers:
        dur = durations.get(class_by_ticker.get(t, "Equity"), 0.0)
        equity_leg = betas[t] * equity_shock
        rate_leg = -dur * rate_move          # bond price approx: dP/P = -D * dy
        stressed[t] = equity_leg + rate_leg
    stressed = pd.Series(stressed, name="scenario_return")

    w = pf.weights.reindex(stressed.index)
    contributions = (w * stressed).rename("contribution")
    portfolio_return = float(contributions.sum())

    return StressResult(
        name=name,
        kind="factor",
        portfolio_return=portfolio_return,
        asset_returns=stressed,
        contributions=contributions,
        extra={
            "equity_shock": equity_shock,
            "rate_shock_bps": rate_shock_bps,
            "betas": betas.to_dict(),
            "durations": durations,
        },
    )


# =============================================================================
# Convenience: run the standard battery
# =============================================================================
def run_standard_stress_battery(pf, market_returns: pd.Series) -> list[StressResult]:
    """All named historical scenarios plus the default factor shock."""
    results = [
        historical_stress(pf, lo, hi, name)
        for name, (lo, hi) in HISTORICAL_SCENARIOS.items()
    ]
    results.append(factor_shock_stress(pf, market_returns))
    return results
