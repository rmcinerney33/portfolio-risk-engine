"""
Precompute the slow artifacts so the API and dashboard never block on a fit.

Generates:
  * data/cache/*.parquet  -- adjusted prices for the portfolio tickers + SPY + VIX
                             (so a deployed instance needs no live yfinance call)
  * artifacts/ml_vol_forecast.parquet -- causal walk-forward ML next-day vol forecast
  * artifacts/ml_model.joblib -- final ML model fit on all data (for reference)
  * artifacts/backtests.parquet -- per-day VaR/ES/realized for every method
                             (now including Parametric-ML-Vol), the slow computation.

Run:  python scripts/precompute.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskengine.data import PriceLoader  # noqa: E402
from riskengine.ml.features import make_dataset  # noqa: E402
from riskengine.ml.vol_model import MLVolatilityForecaster, walk_forward_forecast  # noqa: E402
from riskengine.service import RiskService  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    svc = RiskService()
    print("[precompute] building portfolio (prices -> validate -> returns) ...")
    pf = svc.portfolio()
    print(f"  portfolio ready: {pf.portfolio_returns.size:,} days.")

    print("[precompute] caching SPY + VIX ...")
    PriceLoader().get_prices(["SPY"], start=pf.history_start)
    vix = PriceLoader().get_prices(["^VIX"], start=pf.history_start)["^VIX"]

    print("[precompute] building ML features + walk-forward vol forecast (no lookahead) ...")
    t0 = time.perf_counter()
    ds = make_dataset(pf.portfolio_returns, vix_close=vix)
    ml_pred = walk_forward_forecast(ds.X, ds.y)            # made at each day's close
    ml_vol_forecast = ml_pred.shift(1).dropna()            # align: sigma for the NEXT day
    ml_vol_forecast.name = "ml_vol"
    ARTIFACTS.mkdir(exist_ok=True)
    ml_vol_forecast.to_frame().to_parquet(ARTIFACTS / "ml_vol_forecast.parquet")
    print(f"  ML forecast: {ml_vol_forecast.size:,} days "
          f"({ml_vol_forecast.index.min().date()} -> {ml_vol_forecast.index.max().date()}) "
          f"in {time.perf_counter() - t0:.0f}s.")

    # Final model on all data (reference / potential live retrain).
    MLVolatilityForecaster().fit(ds.X, ds.y).save(ARTIFACTS / "ml_model.joblib")

    # Force the service to pick up the freshly-written ML forecast, then backtest all.
    svc._ml_loaded = False
    print("[precompute] running full rolling backtest incl. Parametric-ML-Vol ...")
    t0 = time.perf_counter()
    path = svc.save_backtests()
    print(f"  backtest artifact written to {path} in {time.perf_counter() - t0:.0f}s.")

    methods = svc.backtest_methods()
    print(f"[precompute] artifact contains {len(methods)} methods: {methods}")
    assert "Parametric-ML-Vol" in methods, "ML variant missing from backtest artifact!"
    print("[precompute] done.")


if __name__ == "__main__":
    main()
