"""
Phase 3 checkpoint: rolling backtest of every method, with formal coverage tests
and breach visualizations.

Deliverables:
  1. Full-period coverage table (Kupiec POF, Christoffersen independence + joint).
  2. Crisis-vs-calm breakdown (where do the models actually break?).
  3. ES diagnostic (predicted ES vs realized loss on breach days).
  4. Breach visualizations: growth of $1 with breach points per method, plus a
     returns-vs-VaR view that makes 2008 clustering visible at a glance.

Run:  python scripts/phase3_checkpoint.py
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

from riskengine.backtest import CRISIS_WINDOWS, kupiec_pof, run_backtest  # noqa: E402
from riskengine.data import Portfolio  # noqa: E402
from riskengine.models import (  # noqa: E402
    HistoricalSimulationVaR,
    MonteCarloVaR,
    ParametricVaR,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
WINDOW = 500
CONFIDENCE = 0.99


def crisis_mask(index: pd.DatetimeIndex) -> pd.Series:
    m = pd.Series(False, index=index)
    for lo, hi in CRISIS_WINDOWS.values():
        m |= (index >= pd.Timestamp(lo)) & (index <= pd.Timestamp(hi))
    return m


def main() -> None:
    pf = Portfolio.from_yaml(ROOT / "config" / "portfolio.yaml").build(verbose=False)

    models = [
        HistoricalSimulationVaR(),
        ParametricVaR("normal", "sample"),
        ParametricVaR("t", "sample"),
        ParametricVaR("normal", "garch"),
        ParametricVaR("t", "garch"),    # combined: adaptive vol AND fat tails
        MonteCarloVaR(n_sims=20_000),   # 20k is ample for the tail; keeps backtest fast
    ]

    print("=" * 80)
    print(f"PHASE 3 — Rolling backtest @ {CONFIDENCE:.0%} VaR, trailing {WINDOW}-day window")
    print("No lookahead: each day's VaR uses only returns through the prior day.")
    print("=" * 80)

    results = {}
    for m in models:
        print(f"  running backtest: {m.name} ...", flush=True)
        results[m.name] = run_backtest(m, pf, window=WINDOW, confidence=CONFIDENCE)

    test_index = next(iter(results.values())).dates
    print(f"\nTest period: {test_index.min().date()} -> {test_index.max().date()} "
          f"({len(test_index):,} days). Expected breaches @ {CONFIDENCE:.0%} = "
          f"{(1 - CONFIDENCE) * len(test_index):.0f}.")

    _full_period_table(results)
    _crisis_breakdown(results)
    _es_diagnostic(results)
    _plot_breaches(pf, results)
    _plot_returns_vs_var(results)
    print("\nFigures: reports/phase3_breaches.png, reports/phase3_returns_vs_var.png")


def _full_period_table(results: dict) -> None:
    print("\n[1] FULL-PERIOD coverage tests (p < 0.05 => REJECT the model)")
    rows = [r.summary_row() for r in results.values()]
    print(tabulate(pd.DataFrame(rows).set_index("method"), headers="keys", tablefmt="github"))
    print("\n  kupiec_p : is the overall breach RATE ~1%?  (low => wrong number of breaches)")
    print("  indep_p  : are breaches INDEPENDENT in time? (low => they CLUSTER in crises)")
    print("  joint_p  : conditional coverage (both at once). verdict FAIL = joint reject.")


def _crisis_breakdown(results: dict) -> None:
    print("\n[2] CRISIS vs CALM breakdown — this is where models break")
    rows = []
    for name, r in results.items():
        cm = crisis_mask(r.dates)
        cr = _mask_result(r, cm)
        ca = _mask_result(r, ~cm)
        p = 1 - r.confidence
        rows.append({
            "method": name,
            "crisis breaches": f"{int(cr.breaches.sum())}/{p * cr.realized.size:.1f}",
            "crisis rate": f"{cr.breaches.mean():.2%}",
            "crisis kupiec_p": round(kupiec_pof(cr.breaches.to_numpy(), r.confidence)["pvalue"], 3),
            "calm breaches": f"{int(ca.breaches.sum())}/{p * ca.realized.size:.1f}",
            "calm rate": f"{ca.breaches.mean():.2%}",
            "calm kupiec_p": round(kupiec_pof(ca.breaches.to_numpy(), r.confidence)["pvalue"], 3),
        })
    print(tabulate(pd.DataFrame(rows).set_index("method"), headers="keys", tablefmt="github"))
    n_crisis = int(crisis_mask(next(iter(results.values())).dates).sum())
    print(f"\n  Crisis = {list(CRISIS_WINDOWS)} ({n_crisis} days). 'breaches/expected' shows how")
    print("  badly each model under-forecasts risk exactly when it matters most.")


def _mask_result(r, mask: pd.Series):
    from riskengine.backtest import BacktestResult
    return BacktestResult(r.method, r.confidence, r.realized[mask.values],
                          r.var[mask.values], r.es[mask.values])


def _es_diagnostic(results: dict) -> None:
    print("\n[3] Expected Shortfall diagnostic (avg predicted ES vs avg realized loss on breach days)")
    rows = []
    for name, r in results.items():
        d = r.es_diagnostic()
        rows.append({
            "method": name,
            "avg predicted ES": f"{d['avg_predicted_es']:.2%}",
            "avg loss when breached": f"{d['avg_breach_loss']:.2%}" if d["n_breaches"] else "n/a",
            "n_breaches": d["n_breaches"],
        })
    print(tabulate(pd.DataFrame(rows).set_index("method"), headers="keys", tablefmt="github"))
    print("  If realized breach losses >> predicted ES, the model under-sizes tail severity too.")


def _plot_breaches(pf: Portfolio, results: dict) -> None:
    """Growth of $1 over the test period with breach days marked, one panel per
    method. Clustering of red marks in 2008/2020 = a model that doesn't adapt."""
    fig, axes = plt.subplots(len(results), 1, figsize=(13, 2.3 * len(results)), sharex=True)
    for ax, (name, r) in zip(axes, results.items()):
        growth = np.exp(r.realized.cumsum())
        ax.plot(growth.index, growth, color="black", lw=0.9)
        br = r.breaches
        ax.scatter(growth.index[br.values], growth[br.values], color="red", s=14, zorder=5,
                   label=f"{int(br.sum())} breaches")
        for lo, hi in CRISIS_WINDOWS.values():
            ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color="grey", alpha=0.18)
        v = r.summary_row()
        ax.set_title(f"{name}  —  {int(br.sum())} breaches (exp {v['expected']}), "
                     f"joint test {v['verdict']} (p={v['joint_p']})", fontsize=10, loc="left")
        ax.set_ylabel("$1 →")
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("date")
    fig.suptitle(f"Growth of $1 with {CONFIDENCE:.0%} VaR breaches marked (crisis windows shaded)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(REPORTS / "phase3_breaches.png", dpi=130)
    plt.close(fig)


def _plot_returns_vs_var(results: dict) -> None:
    """Daily returns vs the -VaR threshold for the Normal vs Historical models,
    zoomed on 2008. Shows the normal VaR line failing to keep up as vol explodes."""
    pick = ["Parametric-Normal", "Historical"]
    fig, axes = plt.subplots(len(pick), 1, figsize=(13, 7), sharex=True)
    zoom = slice("2008-01-01", "2009-07-01")
    for ax, name in zip(axes, pick):
        r = results[name]
        ret = r.realized.loc[zoom]
        var = r.var.loc[zoom]
        br = r.breaches.loc[zoom]
        ax.plot(ret.index, ret * 100, color="steelblue", lw=0.8, label="daily return")
        ax.plot(var.index, -var * 100, color="black", lw=1.3, label="-VaR (99%) threshold")
        ax.scatter(ret.index[br.values], ret[br.values] * 100, color="red", s=22, zorder=5,
                   label="breach")
        ax.set_title(f"{name} — 2008 GFC ({int(br.sum())} breaches in window)", fontsize=10, loc="left")
        ax.set_ylabel("daily return (%)")
        ax.legend(fontsize=8, loc="lower left"); ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("date")
    fig.suptitle("Returns vs VaR threshold through the 2008 crisis", fontsize=13)
    fig.tight_layout()
    fig.savefig(REPORTS / "phase3_returns_vs_var.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
