"""
Service layer shared by the FastAPI backend and the Streamlit dashboard.

This is the single cached core. It hides three performance realities behind clean,
JSON-able methods:

  * Building the portfolio downloads/loads ~20 years of prices -> do it once, cache.
  * The rolling backtest is the only genuinely slow op (~90s) -> it is PRECOMPUTED
    offline by scripts/precompute.py into artifacts/backtests.parquet. At runtime we
    load that artifact and SUBSET it for any requested date range (recomputing the
    coverage tests on a boolean array is instant). No request ever blocks on a fit.
  * Current risk and stress are fast (sub-second) -> computed live.

Everything returns plain dicts/lists so FastAPI (Pydantic) and Streamlit both consume
it without translation.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BacktestResult, CRISIS_WINDOWS, run_backtest
from .data import Portfolio, PriceLoader
from .models import (
    HistoricalSimulationVaR,
    MonteCarloVaR,
    ParametricVaR,
)
from .models.base import RiskInputs
from .stress import HISTORICAL_SCENARIOS, factor_shock_stress, historical_stress

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "portfolio.yaml"
ARTIFACTS = ROOT / "artifacts"
BACKTEST_CONFIDENCE = 0.99      # the precomputed backtest's confidence level
BACKTEST_WINDOW = 500


def _key(name: str) -> str:
    return name.replace("-", "_")


def _model_suite() -> list:
    return [
        HistoricalSimulationVaR(),
        ParametricVaR("normal", "sample"),
        ParametricVaR("t", "sample"),
        ParametricVaR("normal", "garch"),
        ParametricVaR("t", "garch"),
        MonteCarloVaR(n_sims=20_000),
    ]


class RiskService:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG,
                 artifacts_dir: str | Path = ARTIFACTS, window: int = BACKTEST_WINDOW) -> None:
        self.config_path = Path(config_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.window = window
        self._pf: Portfolio | None = None
        self._spy_ret: pd.Series | None = None
        self._backtests: dict[str, BacktestResult] | None = None
        self._ml_forecast: pd.Series | None = None
        self._ml_loaded = False

    # ----------------------------------------------------------------- portfolio
    def portfolio(self) -> Portfolio:
        if self._pf is None:
            self._pf = Portfolio.from_yaml(self.config_path).build(verbose=False)
        return self._pf

    def _market_returns(self) -> pd.Series:
        if self._spy_ret is None:
            spy = PriceLoader().get_prices(["SPY"], start=self.portfolio().history_start)["SPY"]
            self._spy_ret = spy.pct_change().dropna()
        return self._spy_ret

    def composition(self) -> dict:
        pf = self.portfolio()
        return {
            "name": pf.name,
            "history_start": pf.history_start,
            "start": str(pf.portfolio_returns.index.min().date()),
            "end": str(pf.portfolio_returns.index.max().date()),
            "n_days": int(pf.portfolio_returns.size),
            "assets": [
                {"ticker": a.ticker, "name": a.name, "asset_class": a.asset_class,
                 "weight": a.weight}
                for a in pf.assets
            ],
        }

    def summary_stats(self) -> list[dict]:
        stats = self.portfolio().summary_stats().reset_index(names="key")
        return stats.replace({np.nan: None}).to_dict(orient="records")

    def correlation_matrix(self) -> dict:
        corr = self.portfolio().correlation_matrix().round(3)
        return {"tickers": list(corr.columns), "matrix": corr.values.tolist()}

    # -------------------------------------------------------------- current risk
    def current_risk(self, window: int | None = None,
                     confidences: tuple[float, ...] = (0.95, 0.99),
                     horizons: tuple[int, ...] = (1, 10)) -> list[dict]:
        window = window or self.window
        inputs = RiskInputs.from_portfolio(self.portfolio(), window=window)
        out = []
        for model in self._models():
            for c in confidences:
                for h in horizons:
                    est = model.estimate(inputs, confidence=c, horizon=h)
                    out.append({"method": model.name, "confidence": c, "horizon_days": h,
                                "var": round(est.var, 6), "es": round(est.es, 6)})
        return out

    # ----------------------------------------------------- model suite (+ ML)
    def ml_vol_forecast(self) -> pd.Series | None:
        """Load the precomputed walk-forward ML vol forecast artifact, if present."""
        if not self._ml_loaded:
            path = self.artifacts_dir / "ml_vol_forecast.parquet"
            if path.exists():
                self._ml_forecast = pd.read_parquet(path)["ml_vol"]
            self._ml_loaded = True
        return self._ml_forecast

    def _models(self) -> list:
        """The six base methods, plus Parametric-ML-Vol when its artifact exists."""
        models = _model_suite()
        ml = self.ml_vol_forecast()
        if ml is not None:
            models.append(ParametricVaR("normal", "ml", ml_forecast=ml))
        return models

    # ------------------------------------------------------------------ backtest
    def _ensure_backtests(self) -> dict[str, BacktestResult]:
        if self._backtests is not None:
            return self._backtests
        artifact = self.artifacts_dir / "backtests.parquet"
        if artifact.exists():
            self._backtests = self._load_backtests(artifact)
        else:
            self._backtests = self._compute_backtests()
        return self._backtests

    def _compute_backtests(self) -> dict[str, BacktestResult]:
        pf = self.portfolio()
        return {m.name: run_backtest(m, pf, window=self.window, confidence=BACKTEST_CONFIDENCE)
                for m in self._models()}

    def _load_backtests(self, path: Path) -> dict[str, BacktestResult]:
        df = pd.read_parquet(path)
        realized = df["realized"]
        results = {}
        for col in df.columns:
            if col == "realized" or not col.endswith("::var"):
                continue
            name = col[: -len("::var")]
            var = df[f"{name}::var"]
            # A method may cover fewer dates than the shared index (e.g. the ML
            # variant only starts once it has training history). Restrict each
            # result to that method's own non-NaN dates so its stats are correct.
            mask = var.notna()
            results[name] = BacktestResult(
                method=name, confidence=BACKTEST_CONFIDENCE,
                realized=realized[mask], var=var[mask], es=df[f"{name}::es"][mask],
            )
        return results

    def save_backtests(self, path: Path | None = None) -> Path:
        """Used by precompute.py to persist the slow computation."""
        path = path or (self.artifacts_dir / "backtests.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        bts = self._compute_backtests()
        realized = next(iter(bts.values())).realized
        data = {"realized": realized}
        for name, r in bts.items():
            data[f"{name}::var"] = r.var
            data[f"{name}::es"] = r.es
        pd.DataFrame(data).to_parquet(path)
        self._backtests = bts
        return path

    def backtest_methods(self) -> list[str]:
        return list(self._ensure_backtests().keys())

    def backtest(self, method: str, start: str | None = None, end: str | None = None) -> dict:
        bts = self._ensure_backtests()
        if method not in bts:
            raise KeyError(f"Unknown method '{method}'. Available: {list(bts)}")
        r = bts[method]
        if start or end:
            r = r.subset(start or "1900-01-01", end or "2100-01-01")
        tests = r.coverage_tests()
        es_diag = r.es_diagnostic()
        return {
            "method": method,
            "confidence": r.confidence,
            "start": str(r.dates.min().date()),
            "end": str(r.dates.max().date()),
            "n": int(r.realized.size),
            "breaches": int(r.breaches.sum()),
            "expected_breaches": round((1 - r.confidence) * r.realized.size, 2),
            "breach_rate": round(float(r.breaches.mean()), 5),
            "kupiec": _round_test(tests["kupiec"]),
            "independence": _round_test(tests["independence"]),
            "joint": _round_test(tests["joint"]),
            "es_diagnostic": {k: (round(v, 5) if isinstance(v, float) and np.isfinite(v) else v)
                              for k, v in es_diag.items()},
            "verdict": "PASS" if not tests["joint"]["reject_5pct"] else "FAIL",
        }

    def backtest_series(self, method: str, start: str | None = None, end: str | None = None) -> dict:
        """Per-day series for plotting breaches: cumulative growth + breach flags."""
        bts = self._ensure_backtests()
        r = bts[method]
        if start or end:
            r = r.subset(start or "1900-01-01", end or "2100-01-01")
        growth = np.exp(r.realized.cumsum())
        return {
            "method": method,
            "dates": [str(d.date()) for d in r.dates],
            "cumulative_growth": growth.round(4).tolist(),
            "returns": r.realized.round(6).tolist(),
            "var": r.var.round(6).tolist(),
            "breach": r.breaches.tolist(),
        }

    # -------------------------------------------------------------------- stress
    def stress_scenarios(self) -> list[dict]:
        pf = self.portfolio()
        results = [historical_stress(pf, lo, hi, name)
                   for name, (lo, hi) in HISTORICAL_SCENARIOS.items()]
        results.append(factor_shock_stress(pf, self._market_returns()))
        return [self._stress_to_dict(r) for r in results]

    def factor_stress(self, equity_shock: float = -0.15, rate_shock_bps: float = 100.0) -> dict:
        r = factor_shock_stress(self.portfolio(), self._market_returns(),
                                equity_shock=equity_shock, rate_shock_bps=rate_shock_bps)
        return self._stress_to_dict(r)

    @staticmethod
    def _stress_to_dict(r) -> dict:
        d = {
            "name": r.name, "kind": r.kind,
            "portfolio_return": round(r.portfolio_return, 5),
            "loss": round(r.loss, 5),
            "contributions": {k: round(v, 5) for k, v in r.contributions.items()},
            "asset_returns": {k: round(v, 5) for k, v in r.asset_returns.items()},
        }
        for k in ("start", "end", "n_days", "max_drawdown", "worst_day", "worst_day_date",
                  "equity_shock", "rate_shock_bps"):
            if k in r.extra:
                v = r.extra[k]
                d[k] = round(v, 5) if isinstance(v, float) else v
        return d

    # ----------------------------------------------------- custom portfolio (bonus)
    def custom_portfolio_risk(self, weights: dict[str, float],
                              confidences: tuple[float, ...] = (0.95, 0.99)) -> dict:
        pf = Portfolio.from_weights(weights, name="Custom Portfolio",
                                    history_start=self.portfolio().history_start).build(verbose=False)
        inputs = RiskInputs.from_portfolio(pf, window=self.window)
        risk = []
        for model in _model_suite():
            for c in confidences:
                est = model.estimate(inputs, confidence=c, horizon=1)
                risk.append({"method": model.name, "confidence": c,
                             "var": round(est.var, 6), "es": round(est.es, 6)})
        stats = pf.summary_stats().loc["PORTFOLIO"]
        return {
            "weights": weights,
            "ann_return": round(float(stats["ann_return"]), 5),
            "ann_vol": round(float(stats["ann_vol"]), 5),
            "risk": risk,
        }


def _round_test(t: dict) -> dict:
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in t.items()}


@lru_cache(maxsize=1)
def get_service() -> RiskService:
    """Process-wide singleton so the portfolio + backtests are built/loaded once."""
    return RiskService()
