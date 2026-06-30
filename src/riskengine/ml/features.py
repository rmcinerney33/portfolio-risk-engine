"""
Phase 1: features & target for ML volatility forecasting.

Every feature in row `t` is computable from information available at the CLOSE of
day `t` (no lookahead). The target is forward-looking by construction (that's what
we predict): the realized volatility over the NEXT 5 trading days.

Target (ground truth realized vol)
----------------------------------
We predict the **5-day forward realized volatility**
    rv5_t = sqrt( mean( r_{t+1}^2, ..., r_{t+5}^2 ) )
a smoother, lower-noise proxy than a single |r_{t+1}|. The model is trained on
**log(rv5)** for positivity and better-behaved errors; predictions are exponentiated
back to volatility units. We also keep |r_{t+1}| as a secondary ground-truth proxy
for robustness checks in evaluation.

No-lookahead GARCH feature
--------------------------
GARCH's own conditional volatility is a feature (not just a benchmark). To keep it
causal, it is built with a ROLLING refit on trailing data and a one-step recursion
(same trick as the backtest's GARCH path) -- its parameters never see the future.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EWMA_LAMBDA = 0.94          # RiskMetrics decay
GARCH_FEATURE_WINDOW = 250  # trailing window for the causal GARCH-vol feature
GARCH_FEATURE_REFIT = 21    # refit cadence (days) for that feature
FORWARD_HORIZON = 5         # target = realized vol over the next 5 days


def rolling_garch_sigma(returns: pd.Series, window: int = GARCH_FEATURE_WINDOW,
                        refit_every: int = GARCH_FEATURE_REFIT) -> pd.Series:
    """
    Causal next-day GARCH(1,1) volatility, indexed at each date `d` = GARCH's
    1-step-ahead sigma forecast for d+1 using returns THROUGH d. Refit every
    `refit_every` days; roll the conditional-variance recursion forward in between.
    """
    from ..models.parametric import fit_garch

    r = returns.dropna()
    idx = r.index
    out: dict[pd.Timestamp, float] = {}
    params = None
    h = None  # conditional variance forecast for the NEXT day (return-space)

    for i in range(window - 1, len(idx)):
        if params is None or (i - (window - 1)) % refit_every == 0:
            res = fit_garch(r.iloc[i - window + 1:i + 1], "normal")  # data through day i
            mu = float(res.params.get("mu", 0.0)) / 100.0
            omega = float(res.params["omega"]) / 1e4
            alpha = float(res.params["alpha[1]"])
            beta = float(res.params["beta[1]"])
            params = (mu, omega, alpha, beta)
            fc = res.forecast(horizon=1, reindex=False)   # forecast for day i+1
            h = float(fc.variance.values[-1, 0]) / 1e4
        else:
            mu, omega, alpha, beta = params
            eps = float(r.iloc[i]) - mu                   # today's shock (known at close i)
            h = omega + alpha * eps ** 2 + beta * h        # forecast for i+1
        out[idx[i]] = float(np.sqrt(h))

    return pd.Series(out, name="garch_vol")


def build_features(
    portfolio_returns: pd.Series,
    vix_close: pd.Series | None = None,
    include_garch: bool = True,
) -> pd.DataFrame:
    """Assemble the causal feature matrix indexed by date (one row per day)."""
    r = portfolio_returns.dropna().astype(float)
    f = pd.DataFrame(index=r.index)

    # Lagged returns (today and 5 prior days).
    for k in range(0, 6):
        f[f"ret_lag{k}"] = r.shift(k)

    # Rolling realized volatility (std) over several horizons.
    for w in (5, 10, 20, 60):
        f[f"rvol_{w}"] = r.rolling(w).std()

    # Rolling mean absolute return (an alternative vol proxy).
    for w in (5, 10, 20):
        f[f"mabs_{w}"] = r.abs().rolling(w).mean()

    # Rolling distribution shape.
    for w in (20, 60):
        f[f"skew_{w}"] = r.rolling(w).skew()
        f[f"kurt_{w}"] = r.rolling(w).kurt()

    # EWMA (RiskMetrics) volatility -- a strong causal baseline feature.
    ewma_var = r.pow(2).ewm(alpha=1 - EWMA_LAMBDA, adjust=False).mean()
    f["ewma_vol"] = np.sqrt(ewma_var)

    # GARCH(1,1) conditional vol -- causal rolling refit.
    if include_garch:
        f["garch_vol"] = rolling_garch_sigma(r).reindex(f.index)

    # VIX level + 1-day change (market-wide vol regime). Forward-filled to align to
    # the portfolio calendar; only past/contemporaneous values are used.
    if vix_close is not None:
        vix = vix_close.reindex(r.index).ffill()
        f["vix_level"] = vix
        f["vix_chg"] = vix.pct_change()

    return f


def build_target(portfolio_returns: pd.Series, horizon: int = FORWARD_HORIZON) -> pd.DataFrame:
    """
    Forward realized-vol target. Returns a frame with:
      rv_fwd   : sqrt(mean of squared returns over the next `horizon` days)
      log_rv   : log(rv_fwd)            <- the regression target
      abs_next : |r_{t+1}|              <- secondary ground-truth proxy
    """
    r = portfolio_returns.dropna().astype(float)
    # mean of squared returns over t+1..t+horizon, indexed at t.
    fwd_meansq = r.pow(2).rolling(horizon).mean().shift(-horizon)
    rv_fwd = np.sqrt(fwd_meansq)
    out = pd.DataFrame(index=r.index)
    out["rv_fwd"] = rv_fwd
    out["log_rv"] = np.log(rv_fwd)
    out["abs_next"] = r.shift(-1).abs()
    return out


@dataclass
class Dataset:
    """Aligned features + target with named time-based splits (no shuffle)."""

    X: pd.DataFrame
    y: pd.Series                 # log_rv (regression target)
    extra: pd.DataFrame          # rv_fwd, abs_next, naive forecast, etc.
    train_idx: pd.DatetimeIndex
    val_idx: pd.DatetimeIndex
    test_idx: pd.DatetimeIndex

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)

    def split(self, name: str) -> tuple[pd.DataFrame, pd.Series]:
        idx = {"train": self.train_idx, "val": self.val_idx, "test": self.test_idx}[name]
        return self.X.loc[idx], self.y.loc[idx]


def make_dataset(
    portfolio_returns: pd.Series,
    vix_close: pd.Series | None = None,
    train_end: str = "2017-12-31",
    val_end: str = "2019-12-31",
    include_garch: bool = True,
) -> Dataset:
    """
    Build features + target, drop warmup/forward NaNs, and assign time-based splits:
      train  : ... <= train_end
      val    : train_end < ... <= val_end   (tuning / early stopping)
      test   : ... > val_end                (held out; includes the 2020 stress regime)
    """
    X = build_features(portfolio_returns, vix_close=vix_close, include_garch=include_garch)
    tgt = build_target(portfolio_returns)

    # Naive baseline forecast of next-day vol = trailing 20-day realized vol (causal).
    extra = tgt.copy()
    extra["naive_rvol20"] = X["rvol_20"]

    # Align and drop any row with a missing feature or target (warmup + last `horizon`).
    data = X.join(tgt[["log_rv"]]).dropna()
    X = X.loc[data.index]
    y = data["log_rv"]
    extra = extra.loc[data.index]

    te, ve = pd.Timestamp(train_end), pd.Timestamp(val_end)
    train_idx = X.index[X.index <= te]
    val_idx = X.index[(X.index > te) & (X.index <= ve)]
    test_idx = X.index[X.index > ve]
    return Dataset(X=X, y=y, extra=extra, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
