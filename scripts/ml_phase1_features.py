"""
ML Phase 1 checkpoint: feature set + time-based split, BEFORE any training.

Run:  python scripts/ml_phase1_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskengine.data import Portfolio, PriceLoader  # noqa: E402
from riskengine.ml.features import make_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def fetch_vix(start: str) -> pd.Series | None:
    try:
        vix = PriceLoader().get_prices(["^VIX"], start=start)["^VIX"]
        print(f"  VIX fetched: {vix.notna().sum():,} obs "
              f"({vix.first_valid_index().date()} -> {vix.last_valid_index().date()})")
        return vix
    except Exception as e:  # noqa: BLE001
        print(f"  VIX unavailable ({e}); proceeding without VIX features.")
        return None


def main() -> None:
    pf = Portfolio.from_yaml(ROOT / "config" / "portfolio.yaml").build(verbose=False)
    print("=" * 78)
    print("ML PHASE 1 — features & target")
    print("=" * 78)
    print("Fetching VIX (market-wide vol regime proxy) ...")
    vix = fetch_vix(pf.history_start)

    print("Building feature matrix (causal; GARCH-vol feature uses rolling refit) ...")
    ds = make_dataset(pf.portfolio_returns, vix_close=vix)

    print(f"\n[1] FEATURES ({len(ds.feature_names)} total)")
    groups = {
        "lagged returns": [c for c in ds.feature_names if c.startswith("ret_lag")],
        "rolling vol": [c for c in ds.feature_names if c.startswith("rvol_")],
        "mean |return|": [c for c in ds.feature_names if c.startswith("mabs_")],
        "shape (skew/kurt)": [c for c in ds.feature_names if c.startswith(("skew_", "kurt_"))],
        "EWMA / GARCH vol": [c for c in ds.feature_names if c in ("ewma_vol", "garch_vol")],
        "VIX": [c for c in ds.feature_names if c.startswith("vix")],
    }
    for g, cols in groups.items():
        if cols:
            print(f"  {g:<20} {', '.join(cols)}")

    print("\n[2] TIME-BASED SPLIT (no shuffle, no lookahead)")
    rows = []
    for name, idx in [("train", ds.train_idx), ("val", ds.val_idx), ("test", ds.test_idx)]:
        rows.append({"split": name, "n_days": len(idx),
                     "start": str(idx.min().date()), "end": str(idx.max().date())})
    print(tabulate(pd.DataFrame(rows), headers="keys", tablefmt="github", showindex=False))
    n_stress = int(((ds.test_idx >= pd.Timestamp("2020-02-19")) &
                    (ds.test_idx <= pd.Timestamp("2020-04-30"))).sum())
    print(f"  Test window includes the COVID stress regime ({n_stress} days in Feb-Apr 2020).")

    print("\n[3] TARGET — 5-day forward realized vol (annualized for readability)")
    rv = ds.extra["rv_fwd"] * np.sqrt(252)
    desc = rv.describe()[["mean", "50%", "min", "max"]]
    print(f"  mean {desc['mean']:.1%} | median {desc['50%']:.1%} | "
          f"min {desc['min']:.1%} | max {desc['max']:.1%} (annualized)")
    print("  Regression target is log(daily rv) for positivity + better-behaved errors.")

    print("\n[4] Top feature correlations with the (log-vol) target")
    corr = ds.X.join(ds.y).corr()["log_rv"].drop("log_rv").sort_values(key=abs, ascending=False)
    for name, c in corr.head(8).items():
        print(f"  {name:<14} {c:+.3f}")


if __name__ == "__main__":
    main()
