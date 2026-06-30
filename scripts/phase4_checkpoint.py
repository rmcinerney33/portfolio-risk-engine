"""
Phase 4 checkpoint: stress testing.

Deliverables:
  1. Historical replay of 2008 GFC, COVID crash, 2022 rate selloff on current weights
     (cumulative loss, max drawdown, worst day).
  2. A structural factor-shock scenario (equity drawdown + 100bps rate shock).
  3. Stress losses shown ALONGSIDE the statistical 99% VaR/ES, so the gap between
     "a bad day" and "a named disaster" is explicit.
  4. Per-asset contribution breakdown -- including the moment the bond sleeve stops
     diversifying and starts amplifying.

Run:  python scripts/phase4_checkpoint.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskengine.data import Portfolio, PriceLoader  # noqa: E402
from riskengine.models import HistoricalSimulationVaR, ParametricVaR  # noqa: E402
from riskengine.models.base import RiskInputs  # noqa: E402
from riskengine.stress import (  # noqa: E402
    HISTORICAL_SCENARIOS,
    factor_shock_stress,
    historical_stress,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
WINDOW = 500


def main() -> None:
    pf = Portfolio.from_yaml(ROOT / "config" / "portfolio.yaml").build(verbose=False)

    # Equity market factor for the factor-shock betas.
    spy = PriceLoader().get_prices(["SPY"], start=pf.history_start)["SPY"]
    spy_ret = spy.pct_change().dropna()

    print("=" * 80)
    print(f"PHASE 4 — Stress testing   ({pf.name})")
    print("=" * 80)

    # ---- run scenarios ---------------------------------------------------------
    hist = [historical_stress(pf, lo, hi, name) for name, (lo, hi) in HISTORICAL_SCENARIOS.items()]
    factor = factor_shock_stress(pf, spy_ret, equity_shock=-0.15, rate_shock_bps=100)
    all_results = hist + [factor]

    # ---- [1] historical replay table ------------------------------------------
    print("\n[1] HISTORICAL REPLAY on current weights")
    rows = []
    for r in hist:
        rows.append({
            "scenario": r.name,
            "window": f"{r.extra['start']} -> {r.extra['end']}",
            "days": r.extra["n_days"],
            "total return": f"{r.portfolio_return:+.2%}",
            "max drawdown": f"{r.extra['max_drawdown']:.2%}",
            "worst day": f"{r.extra['worst_day']:.2%} ({r.extra['worst_day_date']})",
        })
    print(tabulate(pd.DataFrame(rows).set_index("scenario"), headers="keys", tablefmt="github"))

    # ---- [2] factor shock breakdown -------------------------------------------
    print("\n[2] FACTOR SHOCK — equity -15% AND rates +100bps (structural, not a replay)")
    fr = pd.DataFrame({
        "asset_class": [a.asset_class for a in pf.assets],
        "weight": [a.weight for a in pf.assets],
        "market_beta": [round(factor.extra["betas"][a.ticker], 2) for a in pf.assets],
        "stressed_return": [f"{factor.asset_returns[a.ticker]:+.2%}" for a in pf.assets],
        "contribution": [f"{factor.contributions[a.ticker]:+.2%}" for a in pf.assets],
    }, index=[a.ticker for a in pf.assets])
    print(tabulate(fr, headers="keys", tablefmt="github"))
    print(f"  => Portfolio scenario return: {factor.portfolio_return:+.2%}")
    print("  Watch TLT: a +100bps rate shock drives a ~ -17% bond move, so the 'safe'")
    print("  sleeve AMPLIFIES the loss instead of cushioning it -- the 2022 failure mode")
    print("  that a pure equity-crash replay (where bonds rally) would completely miss.")

    # ---- [3] stress vs statistical VaR ----------------------------------------
    print("\n[3] STRESS LOSS vs STATISTICAL VaR/ES — the whole point of stress testing")
    inputs = RiskInputs.from_portfolio(pf, window=WINDOW)
    hist_model = HistoricalSimulationVaR()
    gt_model = ParametricVaR("t", "garch")
    var_1d = hist_model.estimate(inputs, 0.99, 1).var
    var_10d = hist_model.estimate(inputs, 0.99, 10).var
    es_10d = hist_model.estimate(inputs, 0.99, 10).es
    print(f"  Statistical 99% VaR (Historical):  1-day = {var_1d:.2%}   10-day = {var_10d:.2%}   "
          f"(10-day ES = {es_10d:.2%})")
    print("  Worst-case scenario losses (multi-week paths):")
    for r in sorted(all_results, key=lambda x: x.portfolio_return):
        mult = r.loss / var_10d if var_10d else float("nan")
        print(f"    {r.name:<32} {r.portfolio_return:+.2%}   "
              f"= {mult:.1f}x the 10-day 99% VaR")
    print("  At the standard 1-day / 10-day reporting horizons, VaR understates these")
    print("  multi-week crisis paths by 2-3x, and a calm trailing window holds no")
    print("  crisis-magnitude days to learn from. That double gap -- horizon AND a")
    print("  benign estimation window -- is why regulators require stress testing on top of VaR.")

    _plot_stress_vs_var(all_results, var_1d, var_10d)
    _plot_contributions(hist[0], factor)
    print("\nFigures: reports/phase4_stress_vs_var.png, reports/phase4_contributions.png")


def _plot_stress_vs_var(results, var_1d, var_10d) -> None:
    names = [r.name for r in results]
    losses = [r.loss * 100 for r in results]
    order = np.argsort(losses)
    names = [names[i] for i in order]
    losses = [losses[i] for i in order]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.barh(names, losses, color="firebrick", alpha=0.85)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.axvline(var_1d * 100, color="navy", ls="--", lw=1.5, label=f"99% 1-day VaR = {var_1d:.1%}")
    ax.axvline(var_10d * 100, color="teal", ls="--", lw=1.5, label=f"99% 10-day VaR = {var_10d:.1%}")
    ax.set_xlabel("portfolio loss (%)")
    ax.set_title("Stress-scenario losses dwarf the statistical VaR")
    ax.legend(); ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "phase4_stress_vs_var.png", dpi=130)
    plt.close(fig)


def _plot_contributions(gfc, factor) -> None:
    """Per-asset contribution: 2008 (bonds cushion) vs rate shock (bonds amplify)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, res, title in [(axes[0], gfc, f"{gfc.name}\n(total {gfc.portfolio_return:+.1%})"),
                           (axes[1], factor, f"{factor.name}\n(total {factor.portfolio_return:+.1%})")]:
        c = res.contributions * 100
        colors = ["seagreen" if v >= 0 else "firebrick" for v in c]
        bars = ax.bar(c.index, c.values, color=colors, alpha=0.85)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("contribution to portfolio return (%)")
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Per-asset loss contribution: when does the bond sleeve help vs hurt?", fontsize=12)
    fig.tight_layout()
    fig.savefig(REPORTS / "phase4_contributions.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
