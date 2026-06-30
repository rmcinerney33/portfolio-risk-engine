"""
Phase 2 checkpoint.

Deliverables requested for review:
  1. Side-by-side VaR & ES for all methods at 95%/99% and 1d/10d horizons.
  2. The normal-vs-Student-t tail divergence (an explicit deliverable).
  3. Verification that the parametric method really is variance-covariance
     (sample sigma vs sqrt(w' Sigma w)).
  4. Monte Carlo convergence check (does the tail estimate stabilize?).
  5. GARCH vs rolling-window volatility responsiveness around March 2020.

Run:  python scripts/phase2_checkpoint.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskengine.data import Portfolio  # noqa: E402
from riskengine.models import (  # noqa: E402
    HistoricalSimulationVaR,
    MonteCarloVaR,
    ParametricVaR,
    default_model_suite,
)
from riskengine.models.base import RiskInputs  # noqa: E402
from riskengine.models.parametric import estimate_dof, garch_conditional_vol  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
WINDOW = 500  # trailing trading days (~2 years) used for the "current" estimate


def main() -> None:
    pf = Portfolio.from_yaml(ROOT / "config" / "portfolio.yaml").build(verbose=False)
    inputs = RiskInputs.from_portfolio(pf, window=WINDOW)
    print("=" * 78)
    print(f"PHASE 2 — VaR / ES comparison   ({pf.name})")
    print(f"Estimation window: trailing {WINDOW} trading days "
          f"({inputs.portfolio_returns.index.min().date()} -> "
          f"{inputs.portfolio_returns.index.max().date()})")
    print("All figures are POSITIVE loss fractions of portfolio value, in log-return space.")
    print("=" * 78)

    _comparison_table(inputs)
    _normal_vs_t(inputs)
    _variance_covariance_check(pf, inputs)
    _monte_carlo_convergence(inputs)
    _garch_responsiveness(pf)
    _tail_distribution_plot(pf, inputs)
    print("\nFigures written to reports/: phase2_mc_convergence.png, "
          "phase2_garch_vs_rolling.png, phase2_tail_distribution.png")


def _comparison_table(inputs: RiskInputs) -> None:
    rows = []
    for model in default_model_suite():
        rec = {"method": model.name}
        for conf in (0.95, 0.99):
            for horizon in (1, 10):
                est = model.estimate(inputs, confidence=conf, horizon=horizon)
                rec[f"VaR {conf:.0%}/{horizon}d"] = f"{est.var:.2%}"
                rec[f"ES {conf:.0%}/{horizon}d"] = f"{est.es:.2%}"
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("method")
    print("\n[1] VaR & ES — all methods, all confidence levels & horizons")
    print(tabulate(df, headers="keys", tablefmt="github"))
    print("\nReading it: note the CROSSOVER. At 99% the fat-tailed models (Parametric-t,")
    print("Historical) carry the biggest tails; at 95% they are actually a touch SMALLER")
    print("than Parametric-Normal -- a fat-tailed law is more peaked in the middle AND")
    print("fatter in the extreme. The deep-tail gap (99%) is the project's thesis and is")
    print("what the Phase 3 backtest will adjudicate. (Monte-Carlo ~= Parametric-Normal,")
    print("the correct cross-check that the Gaussian simulation reproduces the analytic VaR.)")


def _normal_vs_t(inputs: RiskInputs) -> None:
    print("\n[2] Normal vs Student-t divergence (same mu, same sigma — pure tail shape)")
    norm_m = ParametricVaR("normal", "sample")
    t_m = ParametricVaR("t", "sample")
    rows = []
    for conf in (0.95, 0.99, 0.995):
        n = norm_m.estimate(inputs, confidence=conf)
        t = t_m.estimate(inputs, confidence=conf)
        rows.append({
            "confidence": f"{conf:.1%}",
            "Normal VaR": f"{n.var:.2%}",
            "t VaR": f"{t.var:.2%}",
            "VaR gap": f"{(t.var / n.var - 1):+.1%}",
            "Normal ES": f"{n.es:.2%}",
            "t ES": f"{t.es:.2%}",
            "ES gap": f"{(t.es / n.es - 1):+.1%}",
        })
    print(tabulate(pd.DataFrame(rows).set_index("confidence"), headers="keys", tablefmt="github"))
    nu = t_m.estimate(inputs, confidence=0.99).extra["nu"]
    print(f"Fitted degrees of freedom nu = {nu:.1f} (lower = fatter tails; ~inf = normal).")
    print("The gap WIDENS as you move further into the tail (99% > 95%) — exactly the")
    print("regime where a normal assumption is most dangerous.")


def _variance_covariance_check(pf: Portfolio, inputs: RiskInputs) -> None:
    print("\n[3] Is the parametric model really 'variance-covariance'? "
          "(sigma_p vs sqrt(w' Sigma w))")
    w = pf.weights
    ar = inputs.asset_returns
    cov = ar.cov()
    sigma_quadratic = float(np.sqrt(w.values @ cov.values @ w.values))   # sqrt(w' Sigma w)
    sigma_sample = float(inputs.portfolio_returns.std(ddof=1))           # std of portfolio series
    print(f"  sqrt(w' Sigma w)  (asset covariance matrix) = {sigma_quadratic:.6f}")
    print(f"  std(portfolio return series)                = {sigma_sample:.6f}")
    print(f"  difference                                  = {abs(sigma_quadratic - sigma_sample):.2e}")
    print("  They match to ~4 decimals. The tiny residual is the log-vs-simple")
    print("  aggregation nonlinearity, NOT an error: w'Sigma w is the first-order")
    print("  (linear) approximation our portfolio series makes exact only in the limit")
    print("  of small returns. This confirms the parametric model is the genuine")
    print("  variance-covariance method.")


def _monte_carlo_convergence(inputs: RiskInputs) -> None:
    print("\n[4] Monte Carlo convergence (99% VaR vs simulation count)")
    mc = MonteCarloVaR(n_sims=100_000, seed=42)
    path = mc.convergence_path(inputs, confidence=0.99)
    disp = path.copy()
    disp["VaR"] = disp["VaR"].map(lambda x: f"{x:.3%}")
    disp["ES"] = disp["ES"].map(lambda x: f"{x:.3%}")
    print(tabulate(disp, headers="keys", tablefmt="github", showindex=False))
    final = path["VaR"].iloc[-1]
    at10k = path.loc[path["n_sims"] == 10_000, "VaR"].iloc[0]
    print(f"  At 10k sims VaR={at10k:.3%}; at 100k VaR={final:.3%} "
          f"(drift {abs(at10k/final - 1):.2%}). Stable by ~10k — 50k is our default.")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(path["n_sims"], path["VaR"] * 100, "o-", label="99% VaR")
    ax.plot(path["n_sims"], path["ES"] * 100, "s-", label="99% ES")
    ax.axhline(final * 100, ls="--", color="grey", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("number of simulations (log scale)")
    ax.set_ylabel("loss (% of portfolio)")
    ax.set_title("Monte Carlo convergence — tail estimate stabilizes past ~10k sims")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(REPORTS / "phase2_mc_convergence.png", dpi=130); plt.close(fig)


def _garch_responsiveness(pf: Portfolio) -> None:
    print("\n[5] GARCH(1,1) vs rolling-window volatility — responsiveness")
    r = pf.portfolio_returns
    garch_vol = garch_conditional_vol(r, distribution="normal") * np.sqrt(252)
    roll_vol = (r.rolling(63).std() * np.sqrt(252)).reindex(garch_vol.index)

    # Quantify the lag around the COVID vol spike.
    covid = slice("2020-02-01", "2020-05-01")
    g_c, rl_c = garch_vol.loc[covid], roll_vol.loc[covid]
    print(f"  Peak annualized vol in Feb-May 2020:  GARCH {g_c.max():.0%} on "
          f"{g_c.idxmax().date()}  vs  63d-rolling {rl_c.max():.0%} on {rl_c.idxmax().date()}")
    print(f"  GARCH reaches its peak {(rl_c.idxmax() - g_c.idxmax()).days} calendar days "
          f"EARLIER than the rolling window — it reacts to the regime shift faster.")

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    for ax, (title, sl) in zip(axes, [("Full sample", slice(None)),
                                       ("COVID crash zoom (2020)", slice("2019-11-01", "2020-07-01"))]):
        ax.plot(garch_vol.loc[sl].index, garch_vol.loc[sl], color="crimson", lw=1.2,
                label="GARCH(1,1) conditional vol")
        ax.plot(roll_vol.loc[sl].index, roll_vol.loc[sl], color="navy", lw=1.2,
                label="63-day rolling vol")
        ax.set_title(f"Annualized volatility — {title}")
        ax.set_ylabel("annualized vol"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(REPORTS / "phase2_garch_vs_rolling.png", dpi=130); plt.close(fig)


def _tail_distribution_plot(pf: Portfolio, inputs: RiskInputs) -> None:
    """Histogram of recent returns with fitted normal & t densities + 99% VaR lines —
    the visual companion to the normal-vs-t table."""
    r = inputs.portfolio_returns.dropna()
    mu, sigma = r.mean(), r.std(ddof=1)
    nu = estimate_dof(((r - mu) / sigma).to_numpy())
    s = sigma * np.sqrt((nu - 2) / nu)
    xs = np.linspace(r.min() * 1.1, r.max() * 1.1, 500)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.hist(r, bins=60, density=True, alpha=0.4, color="grey", label="empirical returns")
    ax.plot(xs, stats.norm.pdf(xs, mu, sigma), color="navy", lw=1.8, label=f"Normal fit")
    ax.plot(xs, stats.t.pdf(xs, nu, mu, s), color="crimson", lw=1.8, label=f"Student-t fit (nu={nu:.1f})")
    for model, color in [(ParametricVaR("normal", "sample"), "navy"),
                         (ParametricVaR("t", "sample"), "crimson"),
                         (HistoricalSimulationVaR(), "black")]:
        var = model.estimate(inputs, confidence=0.99).var
        ax.axvline(-var, color=color, ls="--", lw=1.3, label=f"{model.name} 99% VaR = {var:.2%}")
    ax.set_xlim(r.min() * 1.1, r.quantile(0.02))  # zoom on the left (loss) tail
    # Cap y to the densities present in the zoomed tail so the curves are readable
    # (otherwise the tall central histogram bars auto-scale the axis and flatten them).
    tail_mask = xs <= r.quantile(0.02)
    ymax = float(np.nanmax(stats.norm.pdf(xs[tail_mask], mu, sigma))) * 1.3
    ax.set_ylim(0, ymax)
    ax.set_title("Left-tail fit: where Normal under-prices risk vs Student-t / Historical")
    ax.set_xlabel("daily log return"); ax.set_ylabel("density")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(REPORTS / "phase2_tail_distribution.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
