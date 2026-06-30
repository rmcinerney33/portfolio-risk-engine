"""Tests for the VaR/ES models: closed forms, ordering, Monte Carlo, scaling."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from riskengine.models import (
    HistoricalSimulationVaR,
    MonteCarloVaR,
    MultivariateTMonteCarloVaR,
    ParametricVaR,
    empirical_var_es,
    normal_var_es,
    scale_to_horizon,
    student_t_var_es,
)
from riskengine.models.base import RiskInputs


# ------------------------------------------------------------- closed-form math
def test_normal_var_matches_z_score():
    # mu=0, sigma=1% -> 99% VaR = 2.3263*sigma; ES = sigma*phi(z)/(1-a).
    var, es = normal_var_es(0.0, 0.01, 0.99)
    assert var == pytest.approx(0.01 * stats.norm.ppf(0.99), rel=1e-9)
    assert es == pytest.approx(0.01 * stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01, rel=1e-9)
    assert es > var  # ES is always >= VaR


def test_student_t_has_fatter_tail_than_normal_at_99():
    n_var, n_es = normal_var_es(0.0, 0.01, 0.99)
    t_var, t_es = student_t_var_es(0.0, 0.01, 0.99, nu=4.0)
    assert t_var > n_var
    assert t_es > n_es


def test_student_t_converges_to_normal_as_nu_grows():
    n_var, _ = normal_var_es(0.0, 0.01, 0.99)
    t_var_50, _ = student_t_var_es(0.0, 0.01, 0.99, nu=50)
    t_var_4, _ = student_t_var_es(0.0, 0.01, 0.99, nu=4)
    assert abs(t_var_50 - n_var) < abs(t_var_4 - n_var)
    assert t_var_50 == pytest.approx(n_var, abs=2e-3)


def test_higher_confidence_means_higher_var():
    v95, _ = normal_var_es(0.0, 0.01, 0.95)
    v99, _ = normal_var_es(0.0, 0.01, 0.99)
    assert v99 > v95


# ------------------------------------------------------------- empirical tail
def test_empirical_var_es_known_sample():
    # Returns 1..100 (as fractions). 5% quantile ~ 5th percentile.
    r = np.arange(1, 101) / 100.0 - 0.5  # -0.49 .. 0.50
    var, es = empirical_var_es(r, 0.95)
    # 5th percentile of this uniform-ish sample is near -0.45; ES is the mean below it.
    assert var > 0
    assert es >= var


# -------------------------------------------------------------- horizon scaling
def test_sqrt_time_scaling():
    var10, es10 = scale_to_horizon(0.02, 0.025, 10)
    assert var10 == pytest.approx(0.02 * np.sqrt(10))
    assert es10 == pytest.approx(0.025 * np.sqrt(10))


def test_model_horizon_scaling_end_to_end(synthetic_portfolio):
    inp = RiskInputs.from_portfolio(synthetic_portfolio, window=500)
    m = ParametricVaR("normal", "sample")
    one = m.estimate(inp, 0.99, 1)
    ten = m.estimate(inp, 0.99, 10)
    assert ten.var == pytest.approx(one.var * np.sqrt(10), rel=1e-9)


# ---------------------------------------------------------------- Monte Carlo
def test_monte_carlo_recovers_analytic_normal(synthetic_portfolio):
    inp = RiskInputs.from_portfolio(synthetic_portfolio, window=2000)
    mc = MonteCarloVaR(n_sims=200_000, seed=7).estimate(inp, 0.99, 1)
    # Analytic normal VaR from the same covariance: sigma_p = sqrt(w' Sigma w).
    cov = inp.asset_returns.cov().to_numpy()
    w = synthetic_portfolio.weights.reindex(inp.asset_returns.columns).to_numpy()
    sigma = np.sqrt(w @ cov @ w)
    mu = float((inp.asset_returns.mean().to_numpy() * w).sum())
    analytic, _ = normal_var_es(mu, sigma, 0.99)
    assert mc.var == pytest.approx(analytic, abs=8e-4)


def test_monte_carlo_is_reproducible(synthetic_portfolio):
    inp = RiskInputs.from_portfolio(synthetic_portfolio, window=1000)
    a = MonteCarloVaR(n_sims=20_000, seed=1).estimate(inp, 0.99, 1).var
    b = MonteCarloVaR(n_sims=20_000, seed=1).estimate(inp, 0.99, 1).var
    assert a == b


def test_monte_carlo_convergence_stabilizes(synthetic_portfolio):
    inp = RiskInputs.from_portfolio(synthetic_portfolio, window=1500)
    path = MonteCarloVaR(seed=3).convergence_path(inp, 0.99,
                                                  sim_counts=(200, 1000, 5000, 50000))
    vars_ = path["VaR"].to_numpy()
    # Late-stage estimates should vary less than early-stage ones.
    early_spread = abs(vars_[1] - vars_[0])
    late_spread = abs(vars_[-1] - vars_[-2])
    assert late_spread <= early_spread


def test_multivariate_t_is_fatter_than_normal_mc(synthetic_portfolio):
    inp = RiskInputs.from_portfolio(synthetic_portfolio, window=2000)
    normal = MonteCarloVaR(n_sims=100_000, seed=5).estimate(inp, 0.99, 1).var
    fat = MultivariateTMonteCarloVaR(n_sims=100_000, seed=5, nu=4).estimate(inp, 0.99, 1).var
    assert fat > normal


def test_monte_carlo_requires_asset_returns(gaussian_returns):
    inp = RiskInputs(portfolio_returns=gaussian_returns)  # no asset_returns/weights
    with pytest.raises(ValueError):
        MonteCarloVaR(n_sims=1000).estimate(inp, 0.99, 1)


# ---------------------------------------------------- historical sim properties
def test_historical_var_is_an_empirical_quantile(gaussian_returns):
    inp = RiskInputs(portfolio_returns=gaussian_returns)
    est = HistoricalSimulationVaR().estimate(inp, 0.99, 1)
    expected = -np.quantile(gaussian_returns.to_numpy(), 0.01)
    assert est.var == pytest.approx(expected, rel=1e-9)


def test_calibrated_on_gaussian_data(gaussian_returns):
    # On clean N(0,1%) data the 99% normal VaR should be ~2.33%.
    inp = RiskInputs(portfolio_returns=gaussian_returns)
    est = ParametricVaR("normal", "sample").estimate(inp, 0.99, 1)
    assert est.var == pytest.approx(0.0233, abs=2e-3)
