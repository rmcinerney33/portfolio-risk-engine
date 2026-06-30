"""Machine-learning volatility forecasting (extension module).

Forecasts next-day portfolio volatility with gradient boosting and benchmarks it
honestly against the existing GARCH(1,1) estimate and a naive realized-vol baseline.
The winning forecast can be swapped into the parametric VaR pipeline as the
`Parametric-ML-Vol` method.
"""
