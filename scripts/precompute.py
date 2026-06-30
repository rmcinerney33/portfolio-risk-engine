"""
Precompute the slow artifacts so the API and dashboard never block on a fit.

Generates:
  * data/cache/*.parquet  -- adjusted prices for the portfolio tickers + SPY
                             (so a deployed instance needs no live yfinance call)
  * artifacts/backtests.parquet -- per-day VaR/ES/realized for every method, the
                             one ~90s computation, done once here.

Run:  python scripts/precompute.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskengine.data import PriceLoader  # noqa: E402
from riskengine.service import RiskService  # noqa: E402


def main() -> None:
    svc = RiskService()
    print("[precompute] building portfolio (prices -> validate -> returns) ...")
    pf = svc.portfolio()
    print(f"  portfolio ready: {pf.portfolio_returns.size:,} days.")

    print("[precompute] caching SPY (factor-shock market proxy) ...")
    PriceLoader().get_prices(["SPY"], start=pf.history_start)

    print("[precompute] running full rolling backtest (this is the slow part) ...")
    t0 = time.perf_counter()
    path = svc.save_backtests()
    print(f"  backtest artifact written to {path} in {time.perf_counter() - t0:.0f}s.")

    # Quick integrity read-back.
    methods = svc.backtest_methods()
    print(f"[precompute] artifact contains {len(methods)} methods: {methods}")
    print("[precompute] done.")


if __name__ == "__main__":
    main()
