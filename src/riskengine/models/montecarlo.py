"""
Method 3: Monte Carlo simulation.

We estimate the asset return mean vector mu and covariance matrix Sigma from the
window, then simulate many one-day draws of the *joint* asset return vector and
re-aggregate them into portfolio returns. VaR/ES are the empirical tail of the
simulated portfolio distribution -- exactly like historical simulation, but on a
synthetic sample we can make arbitrarily large.

Inducing correlation: Cholesky
-------------------------------
Sigma is positive semi-definite, so it factors as Sigma = L @ L.T (L lower
triangular). If Z is a matrix of independent standard-normal draws, then
    X = mu + Z @ L.T
has mean mu and covariance Sigma. This is the cheapest correct way to turn
independent noise into correlated asset returns.

Aggregation respects our return convention
-------------------------------------------
The simulated asset returns are LOG returns. We convert to simple, weight, and
convert back to log so the simulated portfolio return is built the same way as the
real one (simple-space weighting), keeping all three methods comparable.

Extensibility (required, and built in)
--------------------------------------
The ONLY distributional assumption lives in `_draw_iid_shocks`, which returns
independent, unit-variance shocks. Swapping multivariate-t (or any fat-tailed
innovation) in later means overriding that one method -- the Cholesky correlation
step and the aggregation are unchanged. A `MultivariateTMonteCarloVaR` stub shows
exactly where the chi-square scale-mixture would plug in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import RiskEstimate, RiskInputs, RiskModel, empirical_var_es


class MonteCarloVaR(RiskModel):
    name = "MonteCarlo"

    def __init__(self, n_sims: int = 50_000, seed: int | None = 42) -> None:
        self.n_sims = n_sims
        self.seed = seed

    # -- the swappable distributional assumption -------------------------------
    def _draw_iid_shocks(self, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
        """Independent, unit-variance shocks. Normal here; override for fat tails."""
        return rng.standard_normal((n, k))

    # -- core simulation -------------------------------------------------------
    def _simulate_portfolio_returns(
        self, inputs: RiskInputs, n_sims: int, rng: np.random.Generator
    ) -> np.ndarray:
        if inputs.asset_returns is None or inputs.weights is None:
            raise ValueError("MonteCarloVaR needs asset_returns and weights.")
        ar = inputs.asset_returns.dropna(how="any")
        w = inputs.weights.reindex(ar.columns).to_numpy(dtype=float)

        mu = ar.mean().to_numpy()
        sigma = ar.cov().to_numpy()
        L = self._cholesky(sigma)

        k = ar.shape[1]
        shocks = self._draw_iid_shocks(n_sims, k, rng)        # (n, k) iid unit-var
        sim_log = mu + shocks @ L.T                           # correlated log returns
        # log -> simple -> weighted portfolio simple -> portfolio log
        sim_simple = np.expm1(sim_log)
        port_simple = sim_simple @ w
        port_log = np.log1p(port_simple)
        return port_log

    @staticmethod
    def _cholesky(sigma: np.ndarray) -> np.ndarray:
        """Cholesky factor, with a tiny diagonal jitter fallback if the sample
        covariance is numerically not positive-definite."""
        try:
            return np.linalg.cholesky(sigma)
        except np.linalg.LinAlgError:
            jitter = 1e-10 * np.eye(sigma.shape[0])
            return np.linalg.cholesky(sigma + jitter)

    def _estimate_1d(self, inputs: RiskInputs, confidence: float) -> RiskEstimate:
        rng = np.random.default_rng(self.seed)
        port_log = self._simulate_portfolio_returns(inputs, self.n_sims, rng)
        var, es = empirical_var_es(port_log, confidence)
        return RiskEstimate(
            method=self.name,
            confidence=confidence,
            horizon=1,
            var=var,
            es=es,
            extra={"n_sims": self.n_sims, "distribution": "normal"},
        )

    # -- convergence diagnostic ------------------------------------------------
    def convergence_path(
        self,
        inputs: RiskInputs,
        confidence: float = 0.99,
        sim_counts: tuple[int, ...] = (100, 500, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000),
    ) -> pd.DataFrame:
        """
        VaR/ES estimated at increasing simulation counts, to show the tail estimate
        stabilizing. A noisy 99% VaR at N=100 that flattens out by N>=10,000 is the
        evidence that 10k+ sims are 'enough'.
        """
        rng = np.random.default_rng(self.seed)
        max_n = max(sim_counts)
        # Simulate the largest sample ONCE, then read nested prefixes of it so the
        # curve is monotone in information, not contaminated by reseeding noise.
        full = self._simulate_portfolio_returns(inputs, max_n, rng)
        rows = []
        for n in sim_counts:
            var, es = empirical_var_es(full[:n], confidence)
            rows.append({"n_sims": n, "VaR": var, "ES": es})
        return pd.DataFrame(rows)


class MultivariateTMonteCarloVaR(MonteCarloVaR):
    """
    Fat-tailed extension point (multivariate Student-t innovations).

    A multivariate-t is a Gaussian divided by sqrt(chi2_nu / nu): heavier tails,
    AND tail dependence (extreme moves co-occur across assets), which a Gaussian
    copula misses. Only the shock generator changes; correlation (Cholesky) and
    aggregation are inherited unchanged. Implemented but not part of the default
    Phase 2 comparison -- it is the demonstration that the design is extensible.
    """

    name = "MonteCarlo-t"

    def __init__(self, n_sims: int = 50_000, seed: int | None = 42, nu: float = 6.0) -> None:
        super().__init__(n_sims=n_sims, seed=seed)
        self.nu = float(nu)

    def _draw_iid_shocks(self, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
        nu = self.nu
        z = rng.standard_normal((n, k))
        g = rng.chisquare(nu, size=(n, 1))           # one mixing variable per draw
        t = z / np.sqrt(g / nu)                       # multivariate-t, var = nu/(nu-2)
        return t * np.sqrt((nu - 2.0) / nu)           # rescale to unit variance
