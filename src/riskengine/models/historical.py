"""
Method 1: Historical simulation.

The most assumption-light method: it makes NO distributional assumption. It treats
the empirical distribution of past portfolio returns as the forecast for tomorrow.

  VaR_alpha = the (1 - alpha) empirical quantile of past returns, sign-flipped to a
              positive loss (e.g. the 1st percentile of returns for 99% VaR).
  ES_alpha  = the average of all losses at or beyond that quantile.

Strengths: captures the real fat tails and skew in the data automatically -- no
normality assumption to be wrong about.
Weaknesses: (1) it is entirely backward-looking -- it cannot produce a loss larger
than the worst loss in its window; (2) every day in the window is weighted equally,
so it is slow to react to a new volatility regime (a calm trailing window will
under-react going into a crisis). Both weaknesses show up clearly in the backtest.

The trailing window (e.g. 250 or 500 days) is supplied by the caller via
RiskInputs, which is exactly how the rolling backtest feeds it day by day.
"""
from __future__ import annotations

from .base import RiskEstimate, RiskInputs, RiskModel, empirical_var_es


class HistoricalSimulationVaR(RiskModel):
    name = "Historical"

    def _estimate_1d(self, inputs: RiskInputs, confidence: float) -> RiskEstimate:
        r = inputs.portfolio_returns.dropna().to_numpy()
        var, es = empirical_var_es(r, confidence)
        # Number of observations actually in the tail -- a sanity diagnostic. With
        # 500 days at 99% there are only ~5 tail points, so ES is noisy; we surface
        # this so a thin tail is visible rather than hidden.
        n_tail = int((r <= -var).sum())
        return RiskEstimate(
            method=self.name,
            confidence=confidence,
            horizon=1,
            var=var,
            es=es,
            extra={"n_obs": int(r.size), "n_tail": n_tail, "window": int(r.size)},
        )
