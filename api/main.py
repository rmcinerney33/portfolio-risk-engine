"""
FastAPI backend for the portfolio risk engine.

Thin HTTP layer over riskengine.service.RiskService (the shared cached core). The
slow backtest is served from the precomputed artifact, so every endpoint responds
in well under a second. Interactive docs at /docs.

Run:  uvicorn api.main:app --reload      (from the repo root)
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Make `riskengine` importable without an install step.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from riskengine.service import get_service  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the singleton at startup: build the portfolio and load the backtest
    # artifact so the first real request is already fast.
    svc = get_service()
    svc.portfolio()
    svc.backtest_methods()
    yield


app = FastAPI(
    title="Portfolio Risk Engine API",
    version="1.0.0",
    description="Multi-method VaR/ES, backtesting (Kupiec/Christoffersen) and stress testing.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# --------------------------------------------------------------- request bodies
class FactorShockRequest(BaseModel):
    equity_shock: float = Field(-0.15, description="Equity market shock as a simple return, e.g. -0.15 = -15%.")
    rate_shock_bps: float = Field(100.0, description="Parallel rate move in basis points, e.g. +100.")


class CustomPortfolioRequest(BaseModel):
    weights: dict[str, float] = Field(..., description="{ticker: weight}; weights must sum to 1.0.",
                                      examples=[{"AAPL": 0.4, "TLT": 0.4, "GLD": 0.2}])


# ----------------------------------------------------------------------- routes
@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "name": "Portfolio Risk Engine API",
        "docs": "/docs",
        "endpoints": ["/portfolio", "/portfolio/stats", "/portfolio/correlation",
                      "/risk/current", "/backtest/methods", "/backtest/{method}",
                      "/backtest/{method}/series", "/stress", "/stress/factor",
                      "/portfolio/custom"],
    }


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok"}


@app.get("/portfolio", tags=["portfolio"])
def portfolio() -> dict:
    return get_service().composition()


@app.get("/portfolio/stats", tags=["portfolio"])
def portfolio_stats() -> list[dict]:
    return get_service().summary_stats()


@app.get("/portfolio/correlation", tags=["portfolio"])
def portfolio_correlation() -> dict:
    return get_service().correlation_matrix()


@app.get("/risk/current", tags=["risk"])
def risk_current(window: int = Query(500, ge=100, le=3000)) -> list[dict]:
    """Current VaR/ES for every method at 95%/99% and 1-day/10-day horizons."""
    return get_service().current_risk(window=window)


@app.get("/backtest/methods", tags=["backtest"])
def backtest_methods() -> list[str]:
    return get_service().backtest_methods()


@app.get("/backtest/{method}", tags=["backtest"])
def backtest(method: str, start: str | None = None, end: str | None = None) -> dict:
    """Coverage tests (Kupiec, Christoffersen) for `method` over an optional date range."""
    try:
        return get_service().backtest(method, start=start, end=end)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/backtest/{method}/series", tags=["backtest"])
def backtest_series(method: str, start: str | None = None, end: str | None = None) -> dict:
    """Per-day series (growth, returns, VaR, breach flags) for plotting."""
    try:
        return get_service().backtest_series(method, start=start, end=end)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/stress", tags=["stress"])
def stress() -> list[dict]:
    """The standard battery: 2008 GFC, COVID, 2022 selloff + default factor shock."""
    return get_service().stress_scenarios()


@app.post("/stress/factor", tags=["stress"])
def stress_factor(req: FactorShockRequest) -> dict:
    return get_service().factor_stress(equity_shock=req.equity_shock, rate_shock_bps=req.rate_shock_bps)


@app.post("/portfolio/custom", tags=["portfolio"])
def custom_portfolio(req: CustomPortfolioRequest) -> dict:
    """Risk metrics for a user-supplied {ticker: weight} portfolio."""
    try:
        return get_service().custom_portfolio_risk(req.weights)
    except Exception as e:  # noqa: BLE001 - surface a clean 400 for bad input
        raise HTTPException(status_code=400, detail=str(e))
