"""
Common interface for the VaR / ES models.

Every method (historical simulation, parametric, Monte Carlo) implements the same
`RiskModel` contract, so they are genuinely swappable and can be compared
apples-to-apples in the checkpoint and the backtest.

Sign / units convention (used everywhere)
------------------------------------------
* We work in LOG-return space. The portfolio's daily P&L is its daily log return
  r_t; a LOSS is L_t = -r_t. Using log returns consistently across all three
  methods is what makes the comparison fair, and log returns are time-additive,
  which is what justifies the multi-day horizon aggregation.
* VaR and ES are reported as POSITIVE loss fractions. A 99% 1-day VaR of 0.025
  means: "on 99% of days the loss is no worse than 2.5% of portfolio value; on the
  worst 1% of days it is worse than that."
* ES (a.k.a. CVaR / Expected Shortfall) is the *average* loss on those worst days:
  ES = E[L | L >= VaR]. ES >= VaR always.

Horizon scaling
---------------
1-day estimates are scaled to an h-day horizon with the square-root-of-time rule
(VaR_h = sqrt(h) * VaR_1d). This assumes returns are independent and identically
distributed (IID). They are NOT: real returns show volatility clustering and mild
autocorrelation, so sqrt-time *understates* risk when a high-vol day tends to be
followed by another high-vol day. We use it anyway because it is the regulatory
standard and keeps all three methods comparable; the caveat is documented and the
GARCH model is our concrete demonstration of where the IID assumption fails.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class RiskInputs:
    """Everything a model might need. Different models use different fields."""

    portfolio_returns: pd.Series                  # always required (log returns)
    asset_returns: pd.DataFrame | None = None     # needed by Monte Carlo
    weights: pd.Series | None = None              # needed by Monte Carlo

    @classmethod
    def from_portfolio(cls, pf, window: int | None = None) -> "RiskInputs":
        """Build inputs from a built Portfolio, optionally restricted to the
        trailing `window` observations (the rolling-window convention used for a
        'current' estimate and for backtesting)."""
        pr = pf.portfolio_returns
        ar = pf.asset_log_returns
        if window is not None:
            pr = pr.iloc[-window:]
            ar = ar.iloc[-window:]
        return cls(portfolio_returns=pr, asset_returns=ar, weights=pf.weights)


@dataclass
class RiskEstimate:
    """A single VaR/ES estimate plus diagnostic extras."""

    method: str
    confidence: float
    horizon: int
    var: float                       # positive loss fraction
    es: float                        # positive loss fraction
    extra: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "method": self.method,
            "confidence": self.confidence,
            "horizon_days": self.horizon,
            "VaR": self.var,
            "ES": self.es,
        }

    def __str__(self) -> str:
        return (f"{self.method} | {self.confidence:.0%} {self.horizon}d  "
                f"VaR={self.var:.4%}  ES={self.es:.4%}")


def scale_to_horizon(var_1d: float, es_1d: float, horizon: int) -> tuple[float, float]:
    """Square-root-of-time scaling. See module docstring for the IID caveat."""
    f = np.sqrt(horizon)
    return var_1d * f, es_1d * f


class RiskModel(ABC):
    """Base class. Subclasses implement `_estimate_1d`; horizon scaling is shared."""

    name: str = "base"

    @abstractmethod
    def _estimate_1d(self, inputs: RiskInputs, confidence: float) -> RiskEstimate:
        """Return the 1-day VaR/ES estimate at the given confidence level."""
        raise NotImplementedError

    def estimate(
        self, inputs: RiskInputs, confidence: float = 0.99, horizon: int = 1
    ) -> RiskEstimate:
        est = self._estimate_1d(inputs, confidence)
        if horizon == 1:
            return est
        var_h, es_h = scale_to_horizon(est.var, est.es, horizon)
        extra = {**est.extra, "scaled_from_1d": True, "scaling": "sqrt-time"}
        return RiskEstimate(self.name, confidence, horizon, var_h, es_h, extra)


def empirical_var_es(returns: np.ndarray, confidence: float) -> tuple[float, float]:
    """
    Empirical (non-parametric) VaR and ES from a sample of LOG returns.

    VaR = -(the (1-confidence) quantile of returns)         [positive loss]
    ES  = -(mean of returns at or below that quantile)      [positive loss]

    Shared by historical simulation and Monte Carlo (which both reduce to taking
    the tail of an empirical sample -- one real, one simulated).
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        raise ValueError("No finite returns to estimate VaR from.")
    q = np.quantile(r, 1.0 - confidence)        # e.g. 1st percentile for 99%
    var = -q
    tail = r[r <= q]                             # the worst (1-confidence) fraction
    es = -tail.mean() if tail.size > 0 else var
    return float(var), float(es)
