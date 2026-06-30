"""
Phase 1 checkpoint.

Runs the full data pipeline and prints the deliverables requested for review:
  * data validation report,
  * per-asset + portfolio annualized return / vol / Sharpe,
  * the correlation matrix,
and saves figures (cumulative growth, rolling vol, correlation heatmap) to reports/.

Run:  python scripts/phase1_checkpoint.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tabulate import tabulate

# Make `riskengine` importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskengine.data import Portfolio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "portfolio.yaml"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def fmt_pct(x: float) -> str:
    return f"{x:+.2%}" if pd.notna(x) else "n/a"


def main() -> None:
    pf = Portfolio.from_yaml(CONFIG)
    print("=" * 78)
    print(f"PORTFOLIO: {pf.name}")
    print("=" * 78)
    holdings = pd.DataFrame(
        [(a.ticker, a.name, a.asset_class, f"{a.weight:.0%}") for a in pf.assets],
        columns=["Ticker", "Name", "Class", "Weight"],
    )
    print(tabulate(holdings, headers="keys", tablefmt="github", showindex=False))
    print()

    pf.build()  # download -> validate -> clean -> returns
    print()

    # ---- summary stats ---------------------------------------------------------
    stats = pf.summary_stats()
    disp = stats.copy()
    disp["weight"] = disp["weight"].map(lambda w: f"{w:.0%}")
    disp["ann_return"] = disp["ann_return"].map(fmt_pct)
    disp["ann_vol"] = disp["ann_vol"].map(lambda v: f"{v:.2%}")
    disp["sharpe"] = disp["sharpe"].map(lambda s: f"{s:.2f}")
    disp["skew"] = disp["skew"].map(lambda s: f"{s:+.2f}")
    disp["excess_kurtosis"] = disp["excess_kurtosis"].map(lambda k: f"{k:+.2f}")
    print("ANNUALIZED STATS (daily log returns, 252d/yr; rf = "
          f"{pf.risk_free_rate:.1%})")
    print(tabulate(disp, headers="keys", tablefmt="github"))
    print()
    print("Note: 'excess_kurtosis' > 0 means fatter tails than a normal "
          "distribution. Watch the PORTFOLIO row -- it foreshadows why the\n"
          "parametric-normal VaR model will understate tail risk in Phase 3.")
    print()

    # ---- correlation matrix ----------------------------------------------------
    corr = pf.correlation_matrix()
    print("CORRELATION MATRIX (daily log returns)")
    print(tabulate(corr.round(2), headers="keys", tablefmt="github"))
    print()
    # Highlight the diversifiers.
    eq = [a.ticker for a in pf.assets if a.asset_class == "Equity"]
    for div in ("TLT", "GLD"):
        if div in corr.columns:
            avg_eq_corr = corr.loc[div, eq].mean()
            print(f"  {div} average correlation to the equity sleeve: {avg_eq_corr:+.2f}")
    print()

    # ---- figures ---------------------------------------------------------------
    _plot_cumulative_growth(pf)
    _plot_rolling_vol(pf)
    _plot_corr_heatmap(corr)
    print(f"Figures written to {REPORTS}/ :")
    for f in ("phase1_cumulative_growth.png", "phase1_rolling_vol.png",
              "phase1_correlation_heatmap.png"):
        print(f"  - {f}")


def _plot_cumulative_growth(pf: Portfolio) -> None:
    """Growth of $1 for each asset and the portfolio (log scale)."""
    growth = np.exp(pf.asset_log_returns.cumsum())
    port_growth = np.exp(pf.portfolio_returns.cumsum())

    fig, ax = plt.subplots(figsize=(11, 6))
    for c in growth.columns:
        ax.plot(growth.index, growth[c], lw=1, alpha=0.55, label=c)
    ax.plot(port_growth.index, port_growth, lw=2.4, color="black", label="PORTFOLIO")
    ax.set_yscale("log")
    ax.set_title(f"Growth of $1 (log scale) — {pf.name}")
    ax.set_ylabel("Value of $1 invested")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORTS / "phase1_cumulative_growth.png", dpi=130)
    plt.close(fig)


def _plot_rolling_vol(pf: Portfolio, window: int = 63) -> None:
    """Annualized rolling volatility of the portfolio (63d ~= 1 quarter)."""
    roll_vol = pf.portfolio_returns.rolling(window).std() * np.sqrt(252)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(roll_vol.index, roll_vol, color="crimson", lw=1.3)
    ax.set_title(f"Portfolio annualized rolling volatility ({window}-day window)")
    ax.set_ylabel("Annualized vol")
    ax.grid(True, alpha=0.25)
    # Mark the two crises so the vol spikes are obvious.
    for label, lo, hi in [("2008 GFC", "2008-09-01", "2008-12-01"),
                          ("COVID", "2020-02-20", "2020-04-01")]:
        ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color="grey", alpha=0.2)
    fig.tight_layout()
    fig.savefig(REPORTS / "phase1_rolling_vol.png", dpi=130)
    plt.close(fig)


def _plot_corr_heatmap(corr: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")
    ax.set_title("Correlation of daily log returns")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(REPORTS / "phase1_correlation_heatmap.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
