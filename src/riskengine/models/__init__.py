"""VaR / ES models: a shared interface over three methods."""

from .base import RiskEstimate, RiskInputs, RiskModel, empirical_var_es, scale_to_horizon
from .historical import HistoricalSimulationVaR
from .montecarlo import MonteCarloVaR, MultivariateTMonteCarloVaR
from .parametric import (
    ParametricVaR,
    garch_conditional_vol,
    normal_var_es,
    student_t_var_es,
)

__all__ = [
    "RiskModel",
    "RiskInputs",
    "RiskEstimate",
    "scale_to_horizon",
    "empirical_var_es",
    "HistoricalSimulationVaR",
    "ParametricVaR",
    "MonteCarloVaR",
    "MultivariateTMonteCarloVaR",
    "normal_var_es",
    "student_t_var_es",
    "garch_conditional_vol",
]


def default_model_suite() -> list[RiskModel]:
    """The canonical set compared in the Phase 2 checkpoint and the backtest."""
    return [
        HistoricalSimulationVaR(),
        ParametricVaR(distribution="normal", vol_method="sample"),
        ParametricVaR(distribution="t", vol_method="sample"),
        ParametricVaR(distribution="normal", vol_method="garch"),
        ParametricVaR(distribution="t", vol_method="garch"),   # GARCH vol + fat tails
        MonteCarloVaR(n_sims=50_000),
    ]
