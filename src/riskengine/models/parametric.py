"""
Method 2: Parametric (variance-covariance).

We assume the portfolio return follows a parametric distribution with mean mu and
volatility sigma, and read VaR/ES off the distribution's tail in closed form.

Three knobs, all defensible and all part of the deliverable comparison:

  distribution = "normal"  -> the classic variance-covariance VaR.
  distribution = "t"       -> Student-t innovations (fat tails). The ONLY thing
                             that changes vs normal is the tail SHAPE: we hold mu
                             and sigma identical, so any difference in VaR is
                             purely the fat-tail effect. That isolation is what
                             makes the normal-vs-t comparison clean.

  vol_method   = "sample"  -> sigma from the sample std of portfolio returns. For
                             constant weights this is *identically* the
                             variance-covariance volatility sqrt(w' Sigma w) (we
                             verify this equivalence in the Phase 2 checkpoint).
  vol_method   = "garch"   -> sigma is the 1-step-ahead conditional volatility from
                             a GARCH(1,1) fit. GARCH lets sigma jump the moment
                             volatility regime-shifts (e.g. March 2020) instead of
                             waiting for a slow rolling window to fill up.

Scope note: GARCH is fit UNIVARIATELY on the portfolio return series. A fully
multivariate DCC-GARCH on the asset covariance is deliberately out of scope -- for
a single fixed-weight portfolio the univariate GARCH on the aggregate series
captures the volatility dynamics we care about, with far less fragility.

--- Closed-form tail formulas ---

Normal (loss L = -r, r ~ N(mu, sigma^2)):
    z      = Phi^{-1}(alpha)                       (positive; 2.326 at 99%)
    VaR    = -mu + sigma * z
    ES     = -mu + sigma * phi(z) / (1 - alpha)    (phi = normal pdf)

Student-t: we take a standard t with nu degrees of freedom and rescale it so the
return has std sigma. A standard t_nu has variance nu/(nu-2), so the scale that
gives std sigma is  s = sigma * sqrt((nu - 2) / nu).  With q = t_nu^{-1}(1 - alpha)
(a negative quantile):
    VaR = -(mu + s * q)
    ES  = -mu + s * [ f_nu(q) / (1 - alpha) ] * [ (nu + q^2) / (nu - 1) ]
where f_nu is the standard-t pdf. (ES needs nu > 1; the std rescaling needs nu > 2.)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .base import RiskEstimate, RiskInputs, RiskModel


# ----------------------------------------------------------------- closed forms
def normal_var_es(mu: float, sigma: float, confidence: float) -> tuple[float, float]:
    z = stats.norm.ppf(confidence)
    var = -mu + sigma * z
    es = -mu + sigma * stats.norm.pdf(z) / (1.0 - confidence)
    return float(var), float(es)


def student_t_var_es(
    mu: float, sigma: float, confidence: float, nu: float
) -> tuple[float, float]:
    nu = float(nu)
    if nu <= 2:
        # Variance is undefined; fall back so we never crash a backtest.
        nu = 2.05
    s = sigma * np.sqrt((nu - 2.0) / nu)          # rescale std-> sigma
    p = 1.0 - confidence
    q = stats.t.ppf(p, nu)                         # negative quantile
    var = -(mu + s * q)
    es = -mu + s * (stats.t.pdf(q, nu) / p) * ((nu + q ** 2) / (nu - 1.0))
    return float(var), float(es)


def estimate_dof(standardized: np.ndarray, lo: float = 3.0, hi: float = 50.0) -> float:
    """
    Estimate Student-t degrees of freedom by MLE on standardized returns
    (location fixed at 0). Clipped to [lo, hi]: below ~3 the fit is unstable and
    variance barely exists; above ~50 the t is indistinguishable from a normal.
    Falls back to a kurtosis method-of-moments estimate if the MLE misbehaves.
    """
    x = np.asarray(standardized, dtype=float)
    x = x[np.isfinite(x)]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nu, _, _ = stats.t.fit(x, floc=0.0)
        if not np.isfinite(nu) or nu <= 0:
            raise ValueError
    except Exception:
        # MoM fallback: excess kurtosis k = 6/(nu-4)  =>  nu = 4 + 6/k
        k = max(pd.Series(x).kurt(), 1e-6)
        nu = 4.0 + 6.0 / k
    return float(np.clip(nu, lo, hi))


# --------------------------------------------------------------- GARCH helpers
def fit_garch(returns: pd.Series, distribution: str):
    """Fit a GARCH(1,1) with constant mean. Returns the fitted arch result.
    Returns are scaled to percent (x100) for the optimizer's numerical health."""
    from arch import arch_model  # imported lazily so Phase 1 needs no arch

    dist = "t" if distribution == "t" else "normal"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        am = arch_model(returns.dropna() * 100.0, mean="Constant",
                        vol="Garch", p=1, q=1, dist=dist)
        res = am.fit(disp="off")
    return res


def garch_forecast_mu_sigma(res, distribution: str) -> tuple[float, float, float | None]:
    """One-step-ahead mu and sigma (de-scaled from percent), plus nu if Student-t."""
    fc = res.forecast(horizon=1, reindex=False)
    sigma = float(np.sqrt(fc.variance.values[-1, 0]) / 100.0)
    mu = float(res.params.get("mu", 0.0) / 100.0)
    nu = float(res.params["nu"]) if "nu" in res.params else None
    return mu, sigma, nu


def garch_conditional_vol(returns: pd.Series, distribution: str = "normal") -> pd.Series:
    """In-sample conditional volatility series (de-scaled), for the responsiveness
    chart vs a rolling window."""
    res = fit_garch(returns, distribution)
    cv = pd.Series(res.conditional_volatility / 100.0, index=returns.dropna().index)
    cv.name = "garch_cond_vol"
    return cv


# ------------------------------------------------------------------- the model
class ParametricVaR(RiskModel):
    def __init__(self, distribution: str = "normal", vol_method: str = "sample",
                 ml_forecast: pd.Series | None = None) -> None:
        if distribution not in ("normal", "t"):
            raise ValueError("distribution must be 'normal' or 't'")
        if vol_method not in ("sample", "garch", "ml"):
            raise ValueError("vol_method must be 'sample', 'garch' or 'ml'")
        self.distribution = distribution
        self.vol_method = vol_method
        # For vol_method='ml': a date-indexed series of predicted DAILY vol (the VaR
        # sigma) produced by the ML forecaster. Injected so the closed-form VaR is
        # reused unchanged -- only the volatility SOURCE differs.
        self._ml_forecast = ml_forecast
        dist_tag = "Normal" if distribution == "normal" else "t"
        if vol_method == "ml":
            self.name = "Parametric-ML-Vol" if distribution == "normal" else "Parametric-t-ML-Vol"
        else:
            vol_tag = "" if vol_method == "sample" else "-GARCH"
            self.name = f"Parametric-{dist_tag}{vol_tag}"

    def _estimate_1d(self, inputs: RiskInputs, confidence: float) -> RiskEstimate:
        r = inputs.portfolio_returns.dropna()

        if self.vol_method == "garch":
            res = fit_garch(r, self.distribution)
            mu, sigma, nu_garch = garch_forecast_mu_sigma(res, self.distribution)
            nu = nu_garch if self.distribution == "t" else None
        elif self.vol_method == "ml":
            if self._ml_forecast is None:
                raise ValueError("ParametricVaR(vol_method='ml') needs an ml_forecast series.")
            # Most recent ML vol forecast available at/by the end of the window.
            past = self._ml_forecast.loc[self._ml_forecast.index <= r.index[-1]]
            sigma = float(past.iloc[-1]) if len(past) else float(self._ml_forecast.iloc[-1])
            mu = float(r.tail(250).mean())  # modest drift; VaR is dominated by sigma
            nu = estimate_dof(((r - r.mean()) / r.std(ddof=1)).to_numpy()) if self.distribution == "t" else None
        else:
            mu = float(r.mean())
            sigma = float(r.std(ddof=1))
            nu = estimate_dof(((r - mu) / sigma).to_numpy()) if self.distribution == "t" else None

        if self.distribution == "normal":
            var, es = normal_var_es(mu, sigma, confidence)
        else:
            var, es = student_t_var_es(mu, sigma, confidence, nu)

        return RiskEstimate(
            method=self.name,
            confidence=confidence,
            horizon=1,
            var=var,
            es=es,
            extra={"mu": mu, "sigma": sigma, "nu": nu,
                   "distribution": self.distribution, "vol_method": self.vol_method},
        )
