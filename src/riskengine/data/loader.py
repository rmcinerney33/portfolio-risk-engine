"""
Market-data loader.

Responsibilities:
  * Pull daily price history from Yahoo Finance via yfinance.
  * Use ADJUSTED prices (auto_adjust=True) so the series is already corrected for
    stock splits and dividends -- this is what makes day-over-day returns reflect
    an investor's actual total experience rather than mechanical price jumps on
    ex-dividend / split dates.
  * Cache each ticker locally as parquet so we hit the network at most once per
    ticker, and so the whole project is reproducible offline after the first run.
  * Be resilient to Yahoo's rate limiting (HTTP 429) with exponential backoff.

Design note on adjusted prices
-------------------------------
With `auto_adjust=True`, yfinance back-adjusts the OHLC series for both splits and
dividends and returns it in the 'Close' column. We therefore treat 'Close' AS the
adjusted close. We do NOT keep a separate raw close; for a returns-based risk model
the adjusted series is the single source of truth.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    import yfinance as yf
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "yfinance is required. Install with `pip install -r requirements.txt`."
    ) from exc


# Allow the cached series to be this many calendar days short of the requested end
# before we re-download. Markets are closed on weekends/holidays, so the latest
# available bar can legitimately be a few days behind 'today'.
_STALENESS_TOLERANCE_DAYS = 4


class PriceLoader:
    """Fetches and caches adjusted daily close prices."""

    def __init__(
        self,
        cache_dir: str | Path = "data/cache",
        max_retries: int = 5,
        backoff_base_seconds: float = 2.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds

    # ------------------------------------------------------------------ public
    def get_prices(
        self,
        tickers: Iterable[str],
        start: str,
        end: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Return a DataFrame of adjusted close prices indexed by date, one column
        per ticker, covering [start, end].

        Tickers already cached with sufficient coverage are served from disk;
        the rest are downloaded in a single batched request and cached.
        """
        tickers = list(dict.fromkeys(tickers))  # de-dupe, preserve order
        end = end or pd.Timestamp.today().strftime("%Y-%m-%d")

        cached: dict[str, pd.Series] = {}
        to_download: list[str] = []
        for t in tickers:
            series = None if force_refresh else self._load_cached(t)
            if series is not None and self._covers(series, start, end):
                cached[t] = series
            else:
                to_download.append(t)

        if to_download:
            # Download from the earliest start we might ever want so the cache is
            # reusable across date ranges, then persist per-ticker.
            fetched = self._download_with_retry(to_download, start, end)
            for t in to_download:
                if t not in fetched.columns or fetched[t].dropna().empty:
                    raise DataDownloadError(
                        f"No data returned for ticker '{t}'. Is it a valid symbol "
                        f"with history back to {start}?"
                    )
                series = fetched[t].dropna()
                self._save_cache(t, series)
                cached[t] = series

        # Assemble in the user's requested ticker order and slice to [start, end].
        panel = pd.concat([cached[t].rename(t) for t in tickers], axis=1)
        panel = panel.loc[(panel.index >= pd.Timestamp(start)) & (panel.index <= pd.Timestamp(end))]
        panel.index.name = "date"
        return panel.sort_index()

    # --------------------------------------------------------------- internals
    def _cache_path(self, ticker: str) -> Path:
        return self.cache_dir / f"{ticker.upper()}.parquet"

    def _load_cached(self, ticker: str) -> pd.Series | None:
        path = self._cache_path(ticker)
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        # Stored as a one-column frame; return the price series.
        return df.iloc[:, 0]

    def _save_cache(self, ticker: str, series: pd.Series) -> None:
        series.to_frame(name="adj_close").to_parquet(self._cache_path(ticker))

    @staticmethod
    def _covers(series: pd.Series, start: str, end: str) -> bool:
        """True if the cached series spans the requested window (within tolerance)."""
        if series.empty:
            return False
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        starts_early_enough = series.index.min() <= start_ts
        latest_needed = end_ts - pd.Timedelta(days=_STALENESS_TOLERANCE_DAYS)
        ends_late_enough = series.index.max() >= latest_needed
        return bool(starts_early_enough and ends_late_enough)

    def _download_with_retry(
        self, tickers: list[str], start: str, end: str
    ) -> pd.DataFrame:
        """
        Call yfinance with exponential backoff. Yahoo frequently returns HTTP 429
        (or an empty frame) under load; we retry 2s, 4s, 8s, 16s, ... before giving
        up with an actionable error.
        """
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                raw = yf.download(
                    tickers,
                    start=start,
                    end=end,
                    auto_adjust=True,   # adjust for splits AND dividends
                    progress=False,
                    threads=True,
                    actions=False,
                )
                close = self._extract_close(raw, tickers)
                if close is not None and not close.dropna(how="all").empty:
                    return close
                last_err = DataDownloadError("yfinance returned an empty frame")
            except Exception as exc:  # noqa: BLE001 - we want to retry on anything
                last_err = exc

            if attempt < self.max_retries - 1:
                wait = self.backoff_base_seconds * (2 ** attempt)
                print(
                    f"  [loader] download attempt {attempt + 1}/{self.max_retries} "
                    f"failed ({last_err}); retrying in {wait:.0f}s..."
                )
                time.sleep(wait)

        raise DataDownloadError(
            f"Failed to download {tickers} after {self.max_retries} attempts. "
            f"Last error: {last_err}. Yahoo Finance may be rate-limiting; wait a "
            f"minute and re-run (cached tickers will not be re-fetched)."
        )

    @staticmethod
    def _extract_close(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame | None:
        """
        Normalize yfinance's output (whose column layout depends on the number of
        tickers and the yfinance version) into a tidy date-indexed frame of close
        prices with one column per ticker.
        """
        if raw is None or raw.empty:
            return None

        if isinstance(raw.columns, pd.MultiIndex):
            # Columns are (field, ticker) or (ticker, field) depending on version.
            level0 = raw.columns.get_level_values(0)
            if "Close" in set(level0):
                close = raw.xs("Close", axis=1, level=0)
            else:  # 'Close' is on the second level
                close = raw.xs("Close", axis=1, level=1)
        else:
            # Single-ticker download: flat columns ['Open','High',...,'Close'].
            if "Close" not in raw.columns:
                return None
            close = raw[["Close"]].copy()
            close.columns = [tickers[0]]

        # Keep only requested tickers that are present, in a stable layout.
        present = [t for t in tickers if t in close.columns]
        return close[present]


class DataDownloadError(RuntimeError):
    """Raised when price data cannot be obtained for a required ticker."""
