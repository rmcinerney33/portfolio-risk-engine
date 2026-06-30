"""
Data validation.

Before any risk math runs we screen the raw price panel for the failure modes that
silently corrupt a VaR model:

  * MISSING DATA  -- NaNs, or whole trading days absent for some assets, which
    would misalign the cross-asset covariance.
  * GAPS          -- unusually long stretches with no observations (delisting,
    download truncation, a ticker that doesn't actually go back to `start`).
  * STALE PRICES  -- the same price repeated for many days (a feed that stopped
    updating). Stale prices fabricate zero-volatility, which understates VaR.
  * OBVIOUS ERRORS-- non-positive prices, or single-day moves so large they are
    almost certainly bad ticks rather than real returns.

The validator returns a structured report. WARN-level issues are surfaced but do
not stop the pipeline (real crises legitimately produce big moves); ERROR-level
issues (e.g. a ticker with no data) halt it, because computing on them would be
misleading.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd


class Severity(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


@dataclass
class Issue:
    severity: Severity
    code: str
    ticker: str | None
    message: str


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    coverage: pd.DataFrame | None = None  # per-ticker first/last/n/pct_missing

    @property
    def has_errors(self) -> bool:
        return any(i.severity is Severity.ERROR for i in self.issues)

    def add(self, severity: Severity, code: str, message: str, ticker: str | None = None):
        self.issues.append(Issue(severity, code, ticker, message))

    def summary(self) -> str:
        if not self.issues:
            return "Data validation: PASSED (no issues)."
        lines = ["Data validation issues:"]
        for i in self.issues:
            tag = f"[{i.ticker}] " if i.ticker else ""
            lines.append(f"  {i.severity.value:<5} {i.code:<18} {tag}{i.message}")
        return "\n".join(lines)


def validate_prices(
    prices: pd.DataFrame,
    *,
    max_gap_days: int = 7,
    stale_run_threshold: int = 5,
    extreme_log_return: float = 0.40,
    max_missing_fraction: float = 0.02,
) -> ValidationReport:
    """
    Screen an adjusted-close price panel and return a ValidationReport.

    Parameters
    ----------
    max_gap_days : flag a calendar gap between consecutive observations longer
        than this (a normal weekend is 3 days; >7 implies a holiday-week gap is
        fine but a true data hole is not).
    stale_run_threshold : flag a run of this many consecutive identical prices.
    extreme_log_return : flag any |daily log return| above this (0.40 ~= a 33%
        one-day move). These are kept (could be real) but surfaced for eyeballing.
    max_missing_fraction : ERROR if a ticker is missing more than this fraction of
        the common trading calendar.
    """
    report = ValidationReport()

    if prices.empty:
        report.add(Severity.ERROR, "NO_DATA", "Price panel is empty.")
        return report

    # ---- per-ticker coverage table --------------------------------------------
    full_calendar = prices.index
    rows = []
    for t in prices.columns:
        col = prices[t]
        n_obs = int(col.notna().sum())
        n_missing = int(col.isna().sum())
        pct_missing = n_missing / len(full_calendar) if len(full_calendar) else 1.0
        first = col.first_valid_index()
        last = col.last_valid_index()
        rows.append(
            {
                "ticker": t,
                "first": first,
                "last": last,
                "n_obs": n_obs,
                "n_missing": n_missing,
                "pct_missing": round(pct_missing, 4),
            }
        )
    report.coverage = pd.DataFrame(rows).set_index("ticker")

    # ---- 1) missing data -------------------------------------------------------
    for t in prices.columns:
        col = prices[t]
        if col.notna().sum() == 0:
            report.add(Severity.ERROR, "NO_DATA", "No observations at all.", t)
            continue
        pct_missing = report.coverage.loc[t, "pct_missing"]
        if pct_missing > max_missing_fraction:
            report.add(
                Severity.ERROR,
                "EXCESS_MISSING",
                f"{pct_missing:.1%} of the calendar is missing "
                f"(threshold {max_missing_fraction:.1%}).",
                t,
            )
        elif pct_missing > 0:
            report.add(
                Severity.WARN,
                "SOME_MISSING",
                f"{report.coverage.loc[t, 'n_missing']} missing observations "
                f"({pct_missing:.2%}); will be forward-filled / aligned.",
                t,
            )

    # ---- 2) obvious errors: non-positive prices --------------------------------
    nonpos = (prices <= 0).sum()
    for t in prices.columns:
        if nonpos[t] > 0:
            report.add(
                Severity.ERROR,
                "NONPOSITIVE_PRICE",
                f"{int(nonpos[t])} non-positive prices (cannot take a log return).",
                t,
            )

    # ---- 3) gaps in the trading calendar ---------------------------------------
    day_gaps = full_calendar.to_series().diff().dt.days
    long_gaps = day_gaps[day_gaps > max_gap_days]
    if len(long_gaps) > 0:
        worst = long_gaps.max()
        report.add(
            Severity.WARN,
            "CALENDAR_GAP",
            f"{len(long_gaps)} gap(s) > {max_gap_days} calendar days in the index "
            f"(largest {int(worst)} days). Often holidays; verify none are data holes.",
        )

    # ---- 4) stale prices (runs of identical values) ----------------------------
    for t in prices.columns:
        col = prices[t].dropna()
        if col.empty:
            continue
        # Identify maximal runs of identical consecutive prices.
        change_id = (col != col.shift()).cumsum()
        run_lengths = col.groupby(change_id).transform("size")
        max_run = int(run_lengths.max())
        if max_run >= stale_run_threshold:
            # Locate where the worst run starts for a useful message.
            worst_group = run_lengths.idxmax()
            report.add(
                Severity.WARN,
                "STALE_PRICE",
                f"Price repeated unchanged for up to {max_run} consecutive days "
                f"(near {pd.Timestamp(worst_group).date()}). Possible stale feed.",
                t,
            )

    # ---- 5) extreme single-day moves -------------------------------------------
    # Non-positive prices (already flagged as ERROR above) would log to NaN; ignore
    # the resulting numpy warning here -- those rows are caught by check (2).
    with np.errstate(invalid="ignore", divide="ignore"):
        log_ret = np.log(prices / prices.shift(1))
    for t in prices.columns:
        extremes = log_ret[t].dropna()
        hits = extremes[extremes.abs() > extreme_log_return]
        if len(hits) > 0:
            worst_day = hits.abs().idxmax()
            worst_val = hits.loc[worst_day]
            report.add(
                Severity.WARN,
                "EXTREME_MOVE",
                f"{len(hits)} day(s) with |log return| > {extreme_log_return:.0%} "
                f"(worst {worst_val:+.1%} on {pd.Timestamp(worst_day).date()}). "
                f"Kept -- verify it is a real move, not a bad tick.",
                t,
            )

    return report


def clean_prices(prices: pd.DataFrame, max_ffill_days: int = 3) -> pd.DataFrame:
    """
    Align and lightly clean the panel for downstream computation:

      * Restrict to the common date range where ALL assets have started trading
        (so the covariance is estimated on a balanced panel).
      * Forward-fill short internal gaps (<= max_ffill_days), e.g. an asset that
        didn't print on a day another did. We deliberately do NOT forward-fill
        long gaps -- those are flagged as errors instead of being papered over.
      * Drop any remaining rows that still contain NaNs after alignment.

    The forward-fill assumption (a missing day carries the last price, i.e. a zero
    return) is conservative and standard; it is flagged in the README.
    """
    # Common start = the latest "first valid" across assets.
    first_valid = max(prices[c].first_valid_index() for c in prices.columns)
    aligned = prices.loc[prices.index >= first_valid].copy()
    aligned = aligned.ffill(limit=max_ffill_days)
    cleaned = aligned.dropna(how="any")
    return cleaned
