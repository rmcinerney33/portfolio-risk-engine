# Portfolio Risk Engine

A multi-method **Value-at-Risk (VaR)** and **Expected Shortfall (ES)** engine for a
multi-asset portfolio, with rigorous **backtesting** (Kupiec & Christoffersen),
**historical + hypothetical stress testing**, a **FastAPI** backend and a
**Streamlit** dashboard.

The goal is not just to produce VaR numbers — it is to show *where each method
breaks down and why*. A model that fails a backtest in an explainable way (the
parametric-normal model in 2008, for instance) is the whole point.

> **Status:** Phase 1 (data layer) complete. Phases 2–6 in progress.

## Portfolio

A diversified 7-asset portfolio (target weights, rebalanced to target — see
*Modeling assumptions*):

| Class      | Holdings                          | Weight |
|------------|-----------------------------------|--------|
| Equity     | AAPL, MSFT (15% ea); JPM, JNJ, XOM (10% ea) | 60% |
| Bond       | TLT (20+yr Treasuries)            | 25%    |
| Commodity  | GLD (gold)                        | 15%    |

The bond and gold sleeves are deliberately included: they are the assets that
decouple from equities in a crisis, which is what makes the backtest and stress
tests interesting (TLT averages **−0.24** correlation to the equity sleeve).

## Methods (planned)

| Phase | Component |
|-------|-----------|
| 1 | Data layer: yfinance pull, parquet cache, validation, returns ✅ |
| 2 | VaR/ES: historical simulation, parametric (normal + Student-t + GARCH), Monte Carlo |
| 3 | Backtesting: rolling no-lookahead, Kupiec POF, Christoffersen independence + joint |
| 4 | Stress testing: 2008 GFC & COVID replay, factor-shock scenarios |
| 5 | FastAPI backend + Streamlit dashboard |
| 6 | Docs, unit tests, deployment |

## Modeling assumptions (Phase 1)

These are deliberate simplifications, flagged so they can be defended:

1. **Constant (daily-rebalanced) weights.** The portfolio is assumed rebalanced to
   target weights every day, so the weight vector is fixed. This makes the
   covariance math exact but ignores the weight drift a true buy-and-hold portfolio
   would experience between rebalances.
2. **Adjusted prices.** We use split- and dividend-adjusted close prices
   (`auto_adjust=True`), so returns reflect an investor's total experience rather
   than mechanical jumps on ex-div / split dates.
3. **Returns convention.** Portfolio returns are built in *simple* space (the only
   space where cross-asset weighting is exact) and converted to *log* space for the
   models. Asset covariances are estimated on log returns. See `data/returns.py`.
4. **Short gaps forward-filled** (≤ 3 days); longer gaps are flagged as errors
   rather than silently filled.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Phase 1 checkpoint: validation report, annualized stats, correlation matrix, figures
python scripts/phase1_checkpoint.py
```

Market data is cached to `data/cache/*.parquet` on first run, so subsequent runs
are offline and reproducible.

## Project layout

```
config/portfolio.yaml      # editable portfolio: tickers + weights
src/riskengine/data/       # loader, validation, returns, portfolio pipeline
scripts/                   # per-phase checkpoint scripts
tests/                     # unit tests for the risk math (Phase 6)
reports/                   # generated figures
```
