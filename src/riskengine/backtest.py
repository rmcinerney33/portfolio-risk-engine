"""
Phase 3: rolling backtesting with formal coverage tests.

The backtest answers the only question that matters for a VaR model: when we
forecast a 99% VaR every day using ONLY past data, does reality breach it about
1% of the time, and are those breaches spread out, or do they cluster in crises?

No-lookahead protocol
---------------------
For each test day t we estimate VaR_t from the trailing `window` of returns that
ended on day t-1, then compare it to the realized return on day t. A breach
(a.k.a. exception) is realized_return_t < -VaR_t. The estimation window never
contains day t or later, so there is no information leakage.

Three tests (Kupiec 1995; Christoffersen 1998), all likelihood-ratio statistics:

  * Kupiec POF (unconditional coverage):  is the breach RATE right? ~ chi2(1)
  * Christoffersen independence:          are breaches CLUSTERED?   ~ chi2(1)
  * Christoffersen conditional coverage:  joint test (rate AND clustering) ~ chi2(2)

A model can pass Kupiec (right number of breaches overall) yet fail independence
(all its breaches bunched in one week) -- that failure is precisely what reveals a
model that doesn't adapt to volatility regimes. We report all three.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

# Acute crisis windows used for the crisis-vs-calm breakdown.
CRISIS_WINDOWS: dict[str, tuple[str, str]] = {
    "2008 GFC": ("2008-09-01", "2009-03-31"),
    "COVID-19": ("2020-02-20", "2020-04-30"),
}


# =============================================================================
# Coverage tests (pure functions on a boolean breach series)
# =============================================================================
def _xlogy(a: float, b: float) -> float:
    """a * log(b) with the convention 0*log(0) = 0 (and 0*log(anything) = 0)."""
    return 0.0 if a == 0 else a * np.log(b)


def kupiec_pof(breaches: np.ndarray, confidence: float) -> dict:
    """
    Kupiec Proportion-of-Failures test (unconditional coverage).

    H0: the true breach probability equals p = 1 - confidence.
    LR_uc = -2 [ ln L(p) - ln L(pi_hat) ],  pi_hat = x/N observed breach rate.
    LR_uc ~ chi2(1) under H0; reject (model miscalibrated) if p-value < 0.05.
    """
    b = np.asarray(breaches, dtype=bool)
    n = b.size
    x = int(b.sum())
    p = 1.0 - confidence
    pi = x / n if n > 0 else 0.0

    logL_p = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    logL_pi = _xlogy(n - x, 1 - pi) + _xlogy(x, pi)
    lr = max(-2.0 * (logL_p - logL_pi), 0.0)
    pval = float(stats.chi2.sf(lr, df=1))
    return {
        "test": "Kupiec POF",
        "stat": float(lr),
        "pvalue": pval,
        "reject_5pct": pval < 0.05,
        "n": n,
        "breaches": x,
        "expected_breaches": p * n,
        "breach_rate": pi,
        "expected_rate": p,
    }


def _transition_counts(b: np.ndarray) -> tuple[int, int, int, int]:
    prev, cur = b[:-1].astype(int), b[1:].astype(int)
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))
    return n00, n01, n10, n11


def christoffersen_independence(breaches: np.ndarray) -> dict:
    """
    Christoffersen test of serial INDEPENDENCE of breaches (first-order Markov).

    H0: P(breach | breach yesterday) = P(breach | no breach yesterday).
    If they differ, breaches cluster. LR_ind ~ chi2(1).
    """
    b = np.asarray(breaches, dtype=bool)
    n00, n01, n10, n11 = _transition_counts(b)
    n0, n1 = n00 + n01, n10 + n11
    pi01 = n01 / n0 if n0 > 0 else 0.0
    pi11 = n11 / n1 if n1 > 0 else 0.0
    pi = (n01 + n11) / (n0 + n1) if (n0 + n1) > 0 else 0.0

    logL_ind = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    logL_markov = (_xlogy(n00, 1 - pi01) + _xlogy(n01, pi01)
                   + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11))
    lr = max(-2.0 * (logL_ind - logL_markov), 0.0)
    pval = float(stats.chi2.sf(lr, df=1))
    return {
        "test": "Christoffersen independence",
        "stat": float(lr),
        "pvalue": pval,
        "reject_5pct": pval < 0.05,
        "p_breach_after_calm": pi01,
        "p_breach_after_breach": pi11,
        "n11_consecutive_breaches": n11,
    }


def christoffersen_cc(breaches: np.ndarray, confidence: float) -> dict:
    """
    Joint conditional-coverage test: LR_cc = LR_uc + LR_ind ~ chi2(2).
    Tests correct breach rate AND independence simultaneously.
    """
    lr_uc = kupiec_pof(breaches, confidence)["stat"]
    lr_ind = christoffersen_independence(breaches)["stat"]
    lr = lr_uc + lr_ind
    pval = float(stats.chi2.sf(lr, df=2))
    return {
        "test": "Christoffersen CC (joint)",
        "stat": float(lr),
        "pvalue": pval,
        "reject_5pct": pval < 0.05,
    }


# =============================================================================
# Backtest result container
# =============================================================================
@dataclass
class BacktestResult:
    method: str
    confidence: float
    realized: pd.Series        # realized portfolio log returns on test days
    var: pd.Series             # forecast VaR (positive loss) per test day
    es: pd.Series              # forecast ES per test day

    @property
    def breaches(self) -> pd.Series:
        # A breach: the realized return is worse (more negative) than -VaR.
        return self.realized < -self.var

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.realized.index

    def subset(self, start: str, end: str) -> "BacktestResult":
        m = (self.realized.index >= pd.Timestamp(start)) & (self.realized.index <= pd.Timestamp(end))
        return BacktestResult(self.method, self.confidence,
                              self.realized[m], self.var[m], self.es[m])

    def exclude(self, windows: dict[str, tuple[str, str]]) -> "BacktestResult":
        keep = pd.Series(True, index=self.realized.index)
        for lo, hi in windows.values():
            keep &= ~((self.realized.index >= pd.Timestamp(lo)) & (self.realized.index <= pd.Timestamp(hi)))
        return BacktestResult(self.method, self.confidence,
                              self.realized[keep], self.var[keep], self.es[keep])

    # -- aggregate stats -------------------------------------------------------
    def coverage_tests(self) -> dict:
        b = self.breaches.to_numpy()
        return {
            "kupiec": kupiec_pof(b, self.confidence),
            "independence": christoffersen_independence(b),
            "joint": christoffersen_cc(b, self.confidence),
        }

    def es_diagnostic(self) -> dict:
        """Average predicted ES vs average realized loss ON breach days. A well
        calibrated ES should be close to the mean loss when a breach occurs."""
        b = self.breaches
        if b.sum() == 0:
            return {"avg_predicted_es": float(self.es.mean()), "avg_breach_loss": np.nan, "n_breaches": 0}
        return {
            "avg_predicted_es": float(self.es[b].mean()),
            "avg_breach_loss": float(-self.realized[b].mean()),
            "n_breaches": int(b.sum()),
        }

    def summary_row(self) -> dict:
        t = self.coverage_tests()
        return {
            "method": self.method,
            "n": int(self.realized.size),
            "breaches": int(self.breaches.sum()),
            "expected": round(t["kupiec"]["expected_breaches"], 1),
            "breach_rate": f"{t['kupiec']['breach_rate']:.2%}",
            "kupiec_p": round(t["kupiec"]["pvalue"], 3),
            "indep_p": round(t["independence"]["pvalue"], 3),
            "joint_p": round(t["joint"]["pvalue"], 3),
            "verdict": "PASS" if not t["joint"]["reject_5pct"] else "FAIL",
        }


# =============================================================================
# Rolling forecasters (no lookahead)
# =============================================================================
def _generic_rolling_forecast(model, pr, ar, weights, window, confidence) -> tuple[pd.Series, pd.Series]:
    """Day-by-day: estimate VaR for day t from the trailing window ending at t-1.
    Works for any RiskModel via its .estimate(); used for all but GARCH."""
    from .models.base import RiskInputs

    idx = pr.index
    var, es = {}, {}
    pr_vals = pr  # keep as Series for .iloc slicing
    for t in range(window, len(idx)):
        wnd_pr = pr_vals.iloc[t - window:t]
        wnd_ar = ar.iloc[t - window:t] if ar is not None else None
        est = model.estimate(RiskInputs(wnd_pr, wnd_ar, weights), confidence=confidence, horizon=1)
        var[idx[t]] = est.var
        es[idx[t]] = est.es
    return pd.Series(var, name="var"), pd.Series(es, name="es")


def _garch_rolling_forecast(pr, window, confidence, distribution, refit_every) -> tuple[pd.Series, pd.Series]:
    """
    Efficient, no-lookahead GARCH backtest. Refit the GARCH(1,1) parameters every
    `refit_every` days; on every day in between, roll the conditional-variance
    recursion forward with the FIXED parameters and the realized past return:

        h_t = omega + alpha * (r_{t-1} - mu)^2 + beta * h_{t-1}

    This uses only information through t-1, so it is just as lookahead-free as a
    daily refit, at ~1/20th the cost. (Daily refitting gives near-identical VaR;
    the parameters barely move month to month.)
    """
    from .models.parametric import fit_garch, normal_var_es, student_t_var_es

    r = pr.dropna()
    idx = r.index
    var, es = {}, {}
    params = None
    h = None  # conditional variance for "today" (return-space)

    for t in range(window, len(idx)):
        if params is None or (t - window) % refit_every == 0:
            res = fit_garch(r.iloc[t - window:t], distribution)
            mu = float(res.params.get("mu", 0.0)) / 100.0
            omega = float(res.params["omega"]) / 1e4          # variance scale = (x100)^2
            alpha = float(res.params["alpha[1]"])
            beta = float(res.params["beta[1]"])
            nu = float(res.params["nu"]) if "nu" in res.params else None
            params = (mu, omega, alpha, beta, nu)
            # Seed h with arch's own 1-step variance forecast for day t.
            fc = res.forecast(horizon=1, reindex=False)
            h = float(fc.variance.values[-1, 0]) / 1e4
        else:
            mu, omega, alpha, beta, nu = params
            eps = float(r.iloc[t - 1]) - mu                    # yesterday's shock
            h = omega + alpha * eps ** 2 + beta * h            # one-step recursion

        sigma = float(np.sqrt(h))
        if distribution == "normal":
            v, e = normal_var_es(mu, sigma, confidence)
        else:
            v, e = student_t_var_es(mu, sigma, confidence, nu)
        var[idx[t]] = v
        es[idx[t]] = e
    return pd.Series(var, name="var"), pd.Series(es, name="es")


def _ml_rolling_forecast(ml_forecast, pr, window, confidence, distribution) -> tuple[pd.Series, pd.Series]:
    """
    Backtest path for the ML-vol variant. `ml_forecast` is a date-indexed series of
    predicted DAILY vol where `ml_forecast[d]` was produced from features through
    d-1 (the walk-forward, no-lookahead series built by precompute). For each test
    day we read that sigma and apply the same closed-form VaR as the other
    parametric methods. Days before the ML forecast begins (it needs initial
    training history) are skipped, so the ML backtest starts later than the others.
    """
    from .models.parametric import estimate_dof, normal_var_es, student_t_var_es

    r = pr.dropna()
    idx = r.index
    var, es = {}, {}
    fc = ml_forecast.dropna()
    for t in range(window, len(idx)):
        date = idx[t]
        if date not in fc.index:
            continue
        sigma = float(fc.loc[date])
        if not np.isfinite(sigma) or sigma <= 0:
            continue
        wnd = r.iloc[t - window:t]
        mu = float(wnd.mean())
        if distribution == "normal":
            v, e = normal_var_es(mu, sigma, confidence)
        else:
            nu = estimate_dof(((wnd - wnd.mean()) / wnd.std(ddof=1)).to_numpy())
            v, e = student_t_var_es(mu, sigma, confidence, nu)
        var[date] = v
        es[date] = e
    return pd.Series(var, name="var"), pd.Series(es, name="es")


def run_backtest(model, pf, window: int = 500, confidence: float = 0.99,
                 garch_refit_every: int = 21) -> BacktestResult:
    """Run the rolling backtest of `model` over the full forecastable period."""
    from .models.parametric import ParametricVaR

    pr = pf.portfolio_returns
    ar = pf.asset_log_returns
    weights = pf.weights

    if isinstance(model, ParametricVaR) and model.vol_method == "garch":
        var, es = _garch_rolling_forecast(pr, window, confidence, model.distribution, garch_refit_every)
    elif isinstance(model, ParametricVaR) and model.vol_method == "ml":
        var, es = _ml_rolling_forecast(model._ml_forecast, pr, window, confidence, model.distribution)
    else:
        var, es = _generic_rolling_forecast(model, pr, ar, weights, window, confidence)

    realized = pr.reindex(var.index)
    return BacktestResult(model.name, confidence, realized, var, es)
