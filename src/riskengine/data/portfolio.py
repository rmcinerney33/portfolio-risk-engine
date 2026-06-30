"""
Portfolio definition and the end-to-end data pipeline.

`Portfolio` is the single object the rest of the engine talks to. It owns:
  * the asset list + target weights (loaded from config/portfolio.yaml),
  * the cleaned, validated price panel,
  * the per-asset log-return matrix (for covariance / parametric models), and
  * the portfolio log-return series (for historical simulation & backtesting).

Modeling assumption (flagged prominently because it is a real simplification):
  Weights are CONSTANT (the portfolio is rebalanced to target every day). This
  keeps the weight vector fixed so the covariance math is exact, at the cost of
  ignoring intra-period weight drift that a true buy-and-hold portfolio exhibits.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import returns as ret
from .loader import PriceLoader
from .validation import ValidationReport, clean_prices, validate_prices


@dataclass
class Asset:
    ticker: str
    name: str
    asset_class: str
    weight: float


class Portfolio:
    def __init__(
        self,
        assets: list[Asset],
        name: str = "Portfolio",
        history_start: str = "2005-01-03",
        risk_free_rate: float = 0.02,
    ) -> None:
        self.name = name
        self.assets = assets
        self.history_start = history_start
        self.risk_free_rate = risk_free_rate
        self._validate_weights()

        # Populated by build().
        self.prices: pd.DataFrame | None = None
        self.asset_log_returns: pd.DataFrame | None = None
        self.asset_simple_returns: pd.DataFrame | None = None
        self.portfolio_returns: pd.Series | None = None  # LOG returns
        self.validation: ValidationReport | None = None

    # ------------------------------------------------------------- constructors
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Portfolio":
        cfg = yaml.safe_load(Path(path).read_text())
        assets = [
            Asset(
                ticker=a["ticker"],
                name=a.get("name", a["ticker"]),
                asset_class=a.get("asset_class", "Unknown"),
                weight=float(a["weight"]),
            )
            for a in cfg["assets"]
        ]
        return cls(
            assets=assets,
            name=cfg.get("name", "Portfolio"),
            history_start=str(cfg.get("history_start", "2005-01-03")),
            risk_free_rate=float(cfg.get("risk_free_rate", 0.02)),
        )

    @classmethod
    def from_weights(
        cls,
        weights: dict[str, float],
        name: str = "Custom Portfolio",
        history_start: str = "2005-01-03",
        asset_classes: dict[str, str] | None = None,
    ) -> "Portfolio":
        """Build a portfolio from a {ticker: weight} dict (used by the API's
        custom-portfolio endpoint)."""
        asset_classes = asset_classes or {}
        assets = [
            Asset(ticker=t, name=t, asset_class=asset_classes.get(t, "Unknown"), weight=w)
            for t, w in weights.items()
        ]
        return cls(assets=assets, name=name, history_start=history_start)

    # ----------------------------------------------------------------- helpers
    @property
    def tickers(self) -> list[str]:
        return [a.ticker for a in self.assets]

    @property
    def weights(self) -> pd.Series:
        return pd.Series({a.ticker: a.weight for a in self.assets}, name="weight")

    def _validate_weights(self) -> None:
        total = sum(a.weight for a in self.assets)
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(
                f"Portfolio weights must sum to 1.0; got {total:.6f}. "
                f"Adjust config/portfolio.yaml."
            )
        if any(a.weight < 0 for a in self.assets):
            raise ValueError("Negative weights (short positions) are not supported in v1.")

    # ------------------------------------------------------------------- build
    def build(
        self,
        loader: PriceLoader | None = None,
        end: str | None = None,
        force_refresh: bool = False,
        verbose: bool = True,
    ) -> "Portfolio":
        """
        Run the full data pipeline: download -> validate -> clean -> returns.
        Raises if validation finds ERROR-level problems.
        """
        loader = loader or PriceLoader()
        if verbose:
            print(f"[portfolio] Fetching {len(self.tickers)} tickers "
                  f"from {self.history_start} -> {end or 'today'} ...")
        raw_prices = loader.get_prices(
            self.tickers, start=self.history_start, end=end, force_refresh=force_refresh
        )

        # Validate the RAW panel (before cleaning) so problems are reported honestly.
        report = validate_prices(raw_prices)
        self.validation = report
        if verbose:
            print(report.summary())
        if report.has_errors:
            raise ValueError(
                "Data validation found ERROR-level issues (see above). "
                "Refusing to compute risk metrics on bad data."
            )

        # Clean (align to common start, ffill short gaps) and compute returns.
        self.prices = clean_prices(raw_prices)
        self.asset_log_returns = ret.log_returns(self.prices)
        self.asset_simple_returns = ret.simple_returns(self.prices)
        self.portfolio_returns = ret.portfolio_log_returns(
            self.asset_simple_returns, self.weights
        )
        self.portfolio_returns.name = "portfolio_log_return"
        if verbose:
            print(f"[portfolio] Built {len(self.portfolio_returns):,} daily returns "
                  f"({self.portfolio_returns.index.min().date()} -> "
                  f"{self.portfolio_returns.index.max().date()}).")
        return self

    # --------------------------------------------------------------- summaries
    def summary_stats(self, periods_per_year: int = 252) -> pd.DataFrame:
        """Per-asset + portfolio annualized return, vol, and Sharpe."""
        self._require_built()
        cols = list(self.asset_log_returns.columns) + ["PORTFOLIO"]
        log_rets = self.asset_log_returns.copy()
        log_rets["PORTFOLIO"] = self.portfolio_returns

        rows = []
        for c in cols:
            series = log_rets[c].dropna()
            ann_ret = ret.annualize_return(series, periods_per_year)
            ann_vol = float(ret.annualize_vol(series, periods_per_year))
            sharpe = (ann_ret - self.risk_free_rate) / ann_vol if ann_vol > 0 else np.nan
            weight = 1.0 if c == "PORTFOLIO" else self.weights.get(c, np.nan)
            rows.append(
                {
                    "weight": weight,
                    "ann_return": ann_ret,
                    "ann_vol": ann_vol,
                    "sharpe": sharpe,
                    "skew": float(series.skew()),
                    "excess_kurtosis": float(series.kurt()),  # pandas kurt is excess
                }
            )
        return pd.DataFrame(rows, index=cols)

    def correlation_matrix(self) -> pd.DataFrame:
        """Correlation of daily LOG returns across assets."""
        self._require_built()
        return self.asset_log_returns.corr()

    def covariance_matrix(self, annualize: bool = False, periods_per_year: int = 252) -> pd.DataFrame:
        self._require_built()
        cov = self.asset_log_returns.cov()
        return cov * periods_per_year if annualize else cov

    def _require_built(self) -> None:
        if self.portfolio_returns is None:
            raise RuntimeError("Portfolio not built yet -- call .build() first.")
