"""
ML Phase 2 (training) + Phase 3 (evaluation) checkpoint.

Trains the gradient-boosting vol forecaster, reports time-series-CV tuning and
permutation importance, then runs the honest horserace:
    ML  vs  GARCH(1,1)  vs  naive (20-day realized vol)
against realized-vol ground truth, split into 2020 stress vs calm.

Run:  python scripts/ml_checkpoint.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from riskengine.data import Portfolio, PriceLoader  # noqa: E402
from riskengine.ml.features import make_dataset  # noqa: E402
from riskengine.ml.vol_model import MLVolatilityForecaster  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ANN = np.sqrt(252)  # daily -> annualized vol
STRESS = ("2020-02-19", "2020-04-30")


def rmse(f, y):
    m = f.notna() & y.notna()
    return float(np.sqrt(np.mean(((f[m] - y[m]) * ANN) ** 2)))


def mae(f, y):
    m = f.notna() & y.notna()
    return float(np.mean(np.abs((f[m] - y[m]) * ANN)))


def main() -> None:
    pf = Portfolio.from_yaml(ROOT / "config" / "portfolio.yaml").build(verbose=False)
    vix = PriceLoader().get_prices(["^VIX"], start=pf.history_start)["^VIX"]
    ds = make_dataset(pf.portfolio_returns, vix_close=vix)

    Xtr, ytr = ds.split("train")
    Xva, yva = ds.split("val")
    Xte, yte = ds.split("test")

    # ---- Phase 2: tune (time-series CV) on train, fit on train, validate --------
    print("=" * 80)
    print("ML PHASE 2 — training (HistGradientBoosting; time-series CV)")
    print("=" * 80)
    fc = MLVolatilityForecaster()
    best = fc.tune(Xtr, ytr, n_splits=5)
    print(f"  Best params (by expanding-window TimeSeriesSplit CV): "
          f"lr={best['learning_rate']}, leaves={best['max_leaf_nodes']}, "
          f"iters={best['max_iter']}, CV log-vol RMSE={best['_cv_rmse_logvol']}")
    fc.fit(Xtr, ytr)  # fit on train only for a clean validation read

    truth_va = ds.extra.loc[Xva.index, "rv_fwd"]
    ml_va = fc.predict(Xva)
    garch_va = Xva["garch_vol"]
    naive_va = ds.extra.loc[Xva.index, "naive_rvol20"]
    print("\n  Validation RMSE / MAE (annualized vol points) vs realized vol:")
    vrows = [{"forecast": n, "RMSE": f"{rmse(f, truth_va):.2%}", "MAE": f"{mae(f, truth_va):.2%}"}
             for n, f in [("ML", ml_va), ("GARCH", garch_va), ("naive-20d", naive_va)]]
    print(tabulate(pd.DataFrame(vrows), headers="keys", tablefmt="github", showindex=False))

    print("\n  Permutation importance (top 10, on validation):")
    imp = fc.permutation_importance(Xva, yva)
    for name, val in imp.head(10).items():
        print(f"    {name:<14} {val:.4f}")

    # ---- Phase 3: evaluation on the held-out TEST set ---------------------------
    print("\n" + "=" * 80)
    print("ML PHASE 3 — evaluation on TEST (2020+), incl. stress vs calm")
    print("=" * 80)
    # Refit on all pre-test data (train+val) for the strongest honest test model.
    Xtv = pd.concat([Xtr, Xva]); ytv = pd.concat([ytr, yva])
    fc.fit(Xtv, ytv)

    truth = ds.extra.loc[Xte.index, "rv_fwd"]
    abs_next = ds.extra.loc[Xte.index, "abs_next"]
    forecasts = {"ML": fc.predict(Xte), "GARCH": Xte["garch_vol"],
                 "naive-20d": ds.extra.loc[Xte.index, "naive_rvol20"]}

    stress_mask = (Xte.index >= pd.Timestamp(STRESS[0])) & (Xte.index <= pd.Timestamp(STRESS[1]))
    rows = []
    for name, f in forecasts.items():
        rows.append({
            "forecast": name,
            "RMSE all": f"{rmse(f, truth):.2%}",
            "MAE all": f"{mae(f, truth):.2%}",
            "RMSE stress": f"{rmse(f[stress_mask], truth[stress_mask]):.2%}",
            "RMSE calm": f"{rmse(f[~stress_mask], truth[~stress_mask]):.2%}",
            "RMSE vs |r+1|": f"{rmse(f, abs_next):.2%}",
        })
    table = pd.DataFrame(rows)
    print(tabulate(table, headers="keys", tablefmt="github", showindex=False))

    _verdict(table)
    _plot_forecasts(forecasts, truth, REPORTS)
    _plot_importance(imp, REPORTS)
    fc.save(ROOT / "artifacts" / "ml_model.joblib")
    print("\nFigures: reports/ml_vol_forecasts.png, reports/ml_importance.png")
    print("Saved model: artifacts/ml_model.joblib")


def _verdict(table: pd.DataFrame) -> None:
    def num(s):  # parse "12.34%" -> 12.34
        return float(s.strip("%"))
    ml = num(table.loc[table.forecast == "ML", "RMSE all"].iloc[0])
    ga = num(table.loc[table.forecast == "GARCH", "RMSE all"].iloc[0])
    na = num(table.loc[table.forecast == "naive-20d", "RMSE all"].iloc[0])
    print("\n  VERDICT:")
    best = min([("ML", ml), ("GARCH", ga), ("naive-20d", na)], key=lambda x: x[1])
    print(f"    Lowest overall RMSE: {best[0]} ({best[1]:.2f} ann. vol pts).")
    if ml <= ga:
        print(f"    ML beats GARCH on RMSE ({ml:.2f} vs {ga:.2f}). The learned model")
        print("    exploits VIX + multi-horizon vol features GARCH cannot use directly.")
    else:
        print(f"    GARCH beats (or ties) ML on RMSE ({ga:.2f} vs {ml:.2f}). This is a")
        print("    legitimate and common result: GARCH's structural volatility-clustering")
        print("    prior is hard to beat with a generic regressor on ~12 years of one")
        print("    series. Reported honestly rather than tuned until ML 'wins'.")


def _plot_forecasts(forecasts: dict, truth: pd.Series, out: Path) -> None:
    colors = {"ML": "crimson", "GARCH": "navy", "naive-20d": "seagreen"}
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, (title, sl) in zip(axes, [("Full test window", slice(None)),
                                       ("2020 COVID zoom", slice("2020-01-01", "2020-07-01"))]):
        ax.plot(truth.loc[sl].index, truth.loc[sl] * ANN, color="grey", lw=2.2,
                alpha=0.7, label="realized vol (truth)")
        for name, f in forecasts.items():
            ax.plot(f.loc[sl].index, f.loc[sl] * ANN, color=colors[name], lw=1.1, label=name)
        ax.set_title(f"Volatility forecasts vs realized — {title}")
        ax.set_ylabel("annualized vol"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "ml_vol_forecasts.png", dpi=130); plt.close(fig)


def _plot_importance(imp: pd.Series, out: Path) -> None:
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color="slateblue")
    ax.set_title("Permutation importance (RMSE increase when feature shuffled)")
    ax.set_xlabel("importance"); ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "ml_importance.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
