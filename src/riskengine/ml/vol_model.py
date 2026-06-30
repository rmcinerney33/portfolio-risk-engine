"""
Phase 2: gradient-boosting volatility forecaster.

Engine: scikit-learn's HistGradientBoostingRegressor -- histogram-based gradient
boosting in the LightGBM family. Chosen over XGBoost specifically because it needs
no system OpenMP/libomp runtime, so the whole project stays pip-installable and
deployable with zero system dependencies. (An XGBoost/LightGBM swap would be a
one-line change to `_make_estimator`.)

The model regresses **log realized vol** and exponentiates predictions back to
volatility units. Hyperparameters are selected by TIME-SERIES cross-validation
(expanding-window `TimeSeriesSplit`), never plain k-fold -- shuffling would leak
future information into the past.

Importance is measured by **permutation importance** on held-out data (HistGB does
not expose a native gain attribute, and permutation importance is the more honest,
model-agnostic measure anyway).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit

RANDOM_STATE = 42

# Small, deliberately modest grid (the spec says don't over-invest in tuning).
PARAM_GRID = [
    {"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": 400,
     "min_samples_leaf": msl, "l2_regularization": 0.1}
    for lr in (0.03, 0.08)
    for leaves in (15, 31)
    for msl in (40,)
]


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


@dataclass
class MLVolatilityForecaster:
    name: str = "ML-GBR"
    params: dict = field(default_factory=lambda: {
        "learning_rate": 0.08, "max_leaf_nodes": 31, "max_iter": 400,
        "min_samples_leaf": 40, "l2_regularization": 0.1,
    })
    model: HistGradientBoostingRegressor | None = None
    feature_names_: list[str] | None = None

    # ------------------------------------------------------------------ helpers
    def _make_estimator(self, params: dict) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(random_state=RANDOM_STATE,
                                             early_stopping=False, **params)

    # --------------------------------------------------------------------- tune
    def tune(self, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> dict:
        """Pick hyperparameters by expanding-window time-series CV (RMSE on log-vol).
        Returns the best params and stores them on the instance."""
        tscv = TimeSeriesSplit(n_splits=n_splits)
        Xv, yv = X.to_numpy(), y.to_numpy()
        best, best_score = None, np.inf
        for params in PARAM_GRID:
            scores = []
            for tr, te in tscv.split(Xv):
                est = self._make_estimator(params).fit(Xv[tr], yv[tr])
                scores.append(_rmse(est.predict(Xv[te]), yv[te]))
            mean_score = float(np.mean(scores))
            if mean_score < best_score:
                best_score, best = mean_score, params
        self.params = dict(best)
        self.params["_cv_rmse_logvol"] = round(best_score, 5)
        return self.params

    # ---------------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MLVolatilityForecaster":
        self.feature_names_ = list(X.columns)
        params = {k: v for k, v in self.params.items() if not k.startswith("_")}
        self.model = self._make_estimator(params).fit(X.to_numpy(), y.to_numpy())
        return self

    # ------------------------------------------------------------------ predict
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predicted daily volatility (exp of the log-vol regression output)."""
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        X = X[self.feature_names_]  # enforce column order
        pred_log = self.model.predict(X.to_numpy())
        return pd.Series(np.exp(pred_log), index=X.index, name="ml_vol")

    # --------------------------------------------------------------- importance
    def permutation_importance(self, X: pd.DataFrame, y: pd.Series,
                               n_repeats: int = 10) -> pd.Series:
        """Permutation importance on the given (held-out) data, sorted descending."""
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        X = X[self.feature_names_]
        r = permutation_importance(self.model, X.to_numpy(), y.to_numpy(),
                                   n_repeats=n_repeats, random_state=RANDOM_STATE,
                                   scoring="neg_root_mean_squared_error")
        imp = pd.Series(r.importances_mean, index=self.feature_names_, name="importance")
        return imp.sort_values(ascending=False)

    # -------------------------------------------------------------------- io
    def save(self, path: str | Path) -> Path:
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": self.feature_names_,
                     "params": self.params, "name": self.name}, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "MLVolatilityForecaster":
        import joblib
        d = joblib.load(path)
        obj = cls(name=d["name"], params=d["params"])
        obj.model = d["model"]
        obj.feature_names_ = d["feature_names"]
        return obj
