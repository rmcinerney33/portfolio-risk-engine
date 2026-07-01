# Portfolio Risk Engine

A multi-method **Value-at-Risk (VaR)** and **Expected Shortfall (ES)** engine for a
multi-asset portfolio, with rigorous **backtesting** (Kupiec & Christoffersen),
**historical + hypothetical stress testing**, a **FastAPI** backend and an
interactive **Streamlit** dashboard.

The point of this project is not to produce VaR numbers. It is to show *where each
method breaks down, and why* — and to prove it with a no-lookahead backtest over 20
years of real data that spans the 2008 crisis and the 2020 COVID crash.

---

## 🔑 Headline finding

> Estimating a **99% 1-day VaR** every day from 2007–2026 (no lookahead), the
> textbook **parametric-normal** model was breached on **2.16% of days** — more than
> double its 1% budget — and on **14.3% of crisis days** (a "99%" VaR breached
> roughly **1 day in 7**). Swapping in **Student-t** innovations on *identical*
> volatility raised the 99% Expected Shortfall estimate by **~38%** and made the
> model statistically calibrated in calm markets (Kupiec p = 0.21, vs 0.00 for
> normal). A **GARCH-t** model — adaptive volatility *and* fat tails — was the only
> one of six both calm-calibrated **and** crisis-adaptive, cutting crisis breaches
> from 28 to 6.

That single paragraph is the project. Everything below is the machinery that earns
the right to say it.

---

## Quick start (local)

```bash
git clone <this repo> && cd portfolio-risk-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (optional) regenerate the price cache + backtest artifact — already committed
python scripts/precompute.py

# the interactive dashboard (the easiest way to explore everything)
streamlit run dashboard/app.py            # -> http://localhost:8501

# the API (interactive docs at /docs)
uvicorn api.main:app --reload             # -> http://localhost:8000

# the per-phase analysis scripts that produced the figures in reports/
python scripts/phase1_checkpoint.py       # data, stats, correlations
python scripts/phase2_checkpoint.py       # VaR/ES comparison, GARCH, MC convergence
python scripts/phase3_checkpoint.py       # backtest + breach visualizations
python scripts/phase4_checkpoint.py       # stress tests

# the test suite (offline, ~4s)
pytest
```

The committed price cache (`data/cache/`) and backtest artifact
(`artifacts/backtests.parquet`) mean a clean clone runs **without any network call**.

---

## The portfolio

A diversified 7-asset portfolio (editable in [`config/portfolio.yaml`](config/portfolio.yaml)):

| Class      | Holdings                                    | Weight |
|------------|---------------------------------------------|--------|
| Equity     | AAPL, MSFT (15% ea); JPM, JNJ, XOM (10% ea) | 60%    |
| Bond       | TLT (20+yr Treasuries)                      | 25%    |
| Commodity  | GLD (gold)                                  | 15%    |

History runs from **2005-01-03** (the earliest date all assets — GLD is the binding
constraint — have data, and it spans both crises). The bond and gold sleeves are
deliberate: they are the assets that *decouple* from equities in a crisis (TLT
averages **−0.24** correlation to the equity sleeve), which is what makes the
backtest and stress tests interesting. Portfolio summary stats: **+14.6%** annualized
return, **12.2%** vol (below *every* single holding — diversification working),
Sharpe **1.03**, and **excess kurtosis ≈ 9** — the fat tails that doom the normal model.

---

## Methodology — the three methods, explained

All three implement one `RiskModel` interface (`src/riskengine/models/`) so they are
genuinely swappable and compared apples-to-apples. Everything is computed in
**log-return space**; a **loss** is `L = −r`; VaR and ES are reported as **positive
loss fractions**. ES ≥ VaR always.

### 1. Historical simulation
*Make no distributional assumption — let the data's own tail speak.* Sort the
trailing window of portfolio returns; the 99% VaR is the **1st percentile** (sign
flipped to a positive loss); ES is the **average of all losses beyond it**.
- **Strength:** captures the real fat tails and skew automatically.
- **Weakness:** purely backward-looking (it cannot produce a loss worse than the
  worst day in its window) and equal-weights every day, so it reacts slowly to a new
  volatility regime. Both weaknesses are visible in the backtest.

### 2. Parametric (variance-covariance)
*Assume a distribution with mean μ and volatility σ, and read the tail off in closed
form.* Three knobs, each a deliverable:
- **Normal** — the classic. `VaR = −μ + σ·Φ⁻¹(α)`, `ES = −μ + σ·φ(z)/(1−α)`.
  For constant weights, σ here is identically the variance-covariance volatility
  `√(wᵀΣw)` (verified in the Phase 2 checkpoint to 4 decimals).
- **Student-t** — fat tails. We hold μ and σ *identical to the normal model* and
  change only the tail **shape**, so any difference is purely the fat-tail effect.
  We estimate degrees of freedom ν by MLE (≈ 4.2 here — very fat) and use the
  closed-form t tail-expectation for ES.
- **GARCH(1,1) volatility** — instead of a static σ, fit a GARCH(1,1) (via `arch`)
  and use its 1-step-ahead **conditional** volatility, which jumps the instant
  volatility regime-shifts (e.g. March 2020) rather than waiting for a rolling
  window to fill up. *Scope note:* GARCH is fit **univariately on the portfolio
  series** — a full multivariate DCC-GARCH is deliberately out of scope; for a
  single fixed-weight portfolio the univariate fit captures the volatility dynamics
  with far less fragility.

### 3. Monte Carlo
*Simulate the joint behaviour of the assets, then re-aggregate.* Estimate the asset
mean vector and covariance Σ; factor `Σ = LLᵀ` (Cholesky); draw `X = μ + Z·Lᵀ` to
turn independent normal noise into **correlated** asset returns; aggregate to a
portfolio return (in simple space, then back to log — consistent with the other
methods); take the empirical tail of 50,000 simulations.
- **Convergence check:** the 99% VaR is noisy at N=100 and stable by N≈10,000
  (drift to 100k < 2%).
- **Extensible by design:** the *only* distributional assumption lives in one method,
  `_draw_iid_shocks`. A `MultivariateTMonteCarloVaR` subclass swaps in fat-tailed
  (chi-square scale-mixture) draws by overriding just that method — the Cholesky
  correlation and aggregation are inherited unchanged.

### Confidence levels & horizons
All methods compute at **95% and 99%** and at **1-day and 10-day** horizons. The
10-day uses **square-root-of-time scaling** (`VaR₁₀ = √10 · VaR₁`). This assumes IID
returns — which they are **not**: real returns show volatility clustering, so
sqrt-time *understates* multi-day risk when high-vol days cluster. We use it because
it is the regulatory standard and keeps the methods comparable, and the **GARCH
model is the concrete demonstration of where the IID assumption fails**.

---

## Backtesting — the credibility core

For each test day we forecast the 99% VaR from the trailing 500 days ending the
*prior* day (no lookahead), then check whether the next day's loss breached it. We
then run three likelihood-ratio tests (`src/riskengine/backtest.py`):

- **Kupiec POF** — is the breach *rate* right (≈1% for a 99% VaR)? ~ χ²(1)
- **Christoffersen independence** — are breaches *independent*, or do they *cluster*?
  ~ χ²(1)
- **Christoffersen conditional coverage** — joint test of both. ~ χ²(2)

### Results (99% VaR, 4,904 test days 2007–2026, expected 49 breaches)

| Method | Breaches | Rate | Calm Kupiec p | Crisis rate | Joint |
|---|---|---|---|---|---|
| Historical | 69 | 1.41% | **0.57** ✅ | 9.2% | FAIL |
| Parametric-Normal | 106 | 2.16% | 0.00 ❌ | 14.3% | FAIL |
| Parametric-t | 79 | 1.61% | **0.21** ✅ | 11.7% | FAIL |
| Parametric-Normal-GARCH | 90 | 1.84% | 0.00 ❌ | 3.6% | FAIL |
| **Parametric-t-GARCH** | **66** | **1.35%** | **0.07** ✅ | **3.1%** | FAIL |
| Monte Carlo | 105 | 2.14% | 0.00 ❌ | 14.3% | FAIL |

**How to read this — and why "everyone FAILs" is the correct, honest result:**
- The **full-period joint test rejects every model**, because breaches genuinely
  *cluster* in the two crises and the independence test correctly detects it. No
  static-window model eliminates crisis clustering; hiding that would be dishonest.
- The **discriminating** result is the **crisis-vs-calm split**. In *calm* markets,
  Historical and the two t-models are statistically calibrated (Kupiec p > 0.05);
  the normal and Monte-Carlo models are mis-calibrated *everywhere*.
- The proof this is *real and not a bug*: the good models pass Kupiec in calm
  periods. A lookahead error or breach-inflating bug would corrupt calm calibration
  too. The *selective* failure (calm fine, crisis breaks) is the signature of a
  correct backtest. (The GARCH conditional-variance recursion is separately verified
  to match `arch`'s own filter to 1e-18.)
- **GARCH-normal** fixed the *timing* (crisis breaches 28 → 7) but over-breached in
  calm, because normal innovations capture volatility clustering but not conditional
  fat tails. **GARCH-t** added the fat tails and fixed both — the only model both
  calm-calibrated and crisis-adaptive.

See [`reports/phase3_breaches.png`](reports/phase3_breaches.png) (breach map per
method) and [`reports/phase3_returns_vs_var.png`](reports/phase3_returns_vs_var.png)
(the normal VaR line failing to keep up through 2008).

---

## Stress testing

VaR describes a *bad day*; stress tests describe a *named disaster* — a multi-week
path a one-day quantile cannot capture (`src/riskengine/stress.py`).

**Historical replay** of real crises on today's weights:

| Scenario | Total return | Max drawdown |
|---|---|---|
| COVID crash (Feb–Mar 2020) | −18.0% | −18.5% |
| 2022 rate/inflation selloff | −15.7% | −16.7% |
| 2008 GFC (Sep–Nov) | −9.2% | −19.2% |

**Factor shock** (structural, *not* a replay): equity −15% **and** rates +100bps →
**−12.4%**. Equity-market betas are estimated from data (vs SPY); the rate leg hits
bonds via key-rate **duration** (TLT ≈ 17, so +100bps → −17% before the equity offset).

**The finding that anchors the stress-testing story:**

> **The "safe" bond sleeve (TLT) flips role entirely.** In 2008 it was the portfolio's
> single biggest *help* (+3.5% contribution — flight-to-quality rally); in a rate
> shock it is the single biggest *hurt* (−3.4%, larger than any equity). A pure 2008
> replay — where bonds rally — would *completely miss* the 2022-style regime where
> stocks and long bonds fall together. That is why you need a factor shock, not just
> history.

Stress losses run **2–3× the 10-day 99% VaR**; the gap is driven by both the short
reporting horizon and a benign estimation window with no crisis-magnitude days —
exactly why regulators require stress testing on top of VaR. See
[`reports/phase4_contributions.png`](reports/phase4_contributions.png).

---

## ML volatility forecasting (extension)

Can a machine-learning model forecast next-day volatility better than GARCH — and
if so, does that produce a better VaR? We built a gradient-boosting vol forecaster,
benchmarked it honestly, and plugged it into the parametric pipeline as a 7th method
(`src/riskengine/ml/`).

**Model & data.** scikit-learn `HistGradientBoostingRegressor` (LightGBM-family
histogram boosting — chosen over XGBoost so the project stays pip-installable with
no system `libomp` dependency). It regresses **log 5-day-forward realized volatility**
on ~20 causal features: lagged returns, rolling vol (5/10/20/60d), rolling
skew/kurtosis, EWMA (RiskMetrics) vol, a **causal rolling-refit GARCH(1,1) vol**, and
**VIX** level/change. Every feature is computable at the close of day `t`; the target
is the only forward-looking quantity. Time-based splits only (train ≤2017, val
2018–19, test 2020+); hyperparameters by expanding-window `TimeSeriesSplit`.
Top features by permutation importance: **VIX level** (dominant), then the
multi-horizon rolling vols.

**Result 1 — ML wins the forecasting contest.** On the 2020+ test set, against
realized vol:

| Forecast | RMSE (all) | RMSE (2020 stress) | RMSE (calm) |
|---|---|---|---|
| **ML (HistGB)** | **5.70%** | **15.77%** | **5.05%** |
| GARCH(1,1) | 6.29% | 19.45% | 5.35% |
| Naive (rolling-20d) | 6.95% | 24.55% | 5.50% |

ML beats GARCH on RMSE and MAE, in both stress and calm — it exploits VIX and
multi-horizon features GARCH structurally cannot. See
[`reports/ml_vol_forecasts.png`](reports/ml_vol_forecasts.png).

**Result 2 — …but ML *loses* the VaR contest.** Feeding that forecast into the
parametric VaR as `Parametric-ML-Vol` and backtesting on the **same 2010+ window** as
every other method:

| Method | Breach rate | Kupiec p |
|---|---|---|
| Historical | 1.16% | 0.32 ✅ |
| Parametric-t | 1.30% | 0.06 ✅ |
| Parametric-t-GARCH | 1.40% | 0.02 |
| Parametric-Normal | 1.81% | 0.00 |
| Parametric-Normal-GARCH | 1.93% | 0.00 |
| **Parametric-ML-Vol** | **2.49%** | **0.00** |

**The most accurate volatility forecaster produced the *worst* VaR of all seven
methods.** This is the honest, and most interesting, conclusion:

> **Lower vol-RMSE does not mean better VaR coverage — the two objectives are not
> aligned.** RMSE rewards predicting the *conditional mean* of realized volatility.
> VaR coverage rewards a *conservative* buffer that covers the fat left tail of
> daily returns. GARCH's slower, more persistent vol overshoots slightly, and that
> overshoot is accidentally protective; the MSE-optimal ML forecast strips that
> buffer out (and it is trained on a *smoothed* 5-day target and paired with normal
> innovations that ignore conditional fat tails). Better by the ML metric, worse by
> the risk metric.

**The takeaway for the pipeline:** we do **not** swap ML into production VaR — GARCH-t
remains the best risk model. The valuable result is the *demonstration* that a naïve
"the ML model has lower error, ship it" instinct would have made the risk system
worse. A fix worth stating as future work: train with an asymmetric/quantile loss (or
pair the ML vol with Student-t innovations) so the objective matches VaR coverage,
not point accuracy. LSTM was deliberately deferred (heavy dependency for a stretch
goal; gradient boosting was the priority).

---

## Architecture

```
config/portfolio.yaml        editable portfolio (tickers + weights)
src/riskengine/
  data/      loader (yfinance + parquet cache + retry/backoff), validation,
             returns (simple-vs-log conventions), Portfolio pipeline
  models/    RiskModel interface; historical, parametric (normal/t/GARCH), Monte Carlo
  backtest.py  Kupiec/Christoffersen tests + no-lookahead rolling backtest
  stress.py    historical replay + structural factor shock
  service.py   shared cached core used by BOTH the API and the dashboard
api/main.py    FastAPI backend (OpenAPI docs at /docs)
dashboard/app.py   Streamlit dashboard (5 tabs, plain-English labels)
scripts/       per-phase analysis checkpoints + precompute.py
tests/         36 offline unit tests for the risk math
artifacts/     precomputed backtest (so nothing slow runs at request time)
```

**Design decision:** the rolling backtest (~100s) is *precomputed* into
`artifacts/backtests.parquet`. At runtime the service loads it and **subsets it by
date range** (recomputing coverage stats on a boolean array is instant), so no API
request or dashboard interaction ever blocks on a model fit. The dashboard talks to
`RiskService` directly (reliable as a single deployable); the FastAPI app exposes the
same core over HTTP.

---

## Testing

46 unit tests (`pytest`, ~6s, fully offline on synthetic data) cover the risk math —
*not* the dashboard. Highlights: normal VaR vs the z-score, Student-t fatter-than-
normal and its convergence to normal, Monte-Carlo recovering the analytic normal VaR,
the Kupiec statistic against a hand-derived textbook value (12.9555), Christoffersen
rejecting clustered breaches but accepting spread ones, the **no-lookahead property
of the backtest**, the factor-shock signs/aggregation, and (for the ML extension)
that **tampering with future returns cannot change a past row's features** and that
the walk-forward forecast never trains on the year it predicts.

---

## Modeling assumptions & known limitations

Deliberate simplifications, flagged so they can be defended in an interview:

1. **Constant (daily-rebalanced) weights** — the weight vector is fixed, making the
   covariance math exact, but ignoring the weight drift a true buy-and-hold portfolio
   experiences between rebalances.
2. **Adjusted prices** — split/dividend-adjusted close, so returns reflect total
   investor experience, not mechanical ex-div/split jumps.
3. **sqrt-time horizon scaling** assumes IID returns (breaks under volatility
   clustering); used as the regulatory-standard approximation, caveat documented.
4. **Univariate GARCH** on the portfolio series, not multivariate DCC-GARCH.
5. **Factor shock** uses key-rate durations by asset class (TLT = 17) and single-
   factor equity betas — a transparent structural model, not a full term-structure model.
6. **No options / derivatives / non-linear payoffs**, **no short positions**, **single
   currency** — out of scope by design (a tightly-scoped project done well).
7. **Free data (yfinance)** — survivorship and adjustment quirks are possible; a
   pre-compute validation step screens for gaps, stale prices and bad ticks.

---

## Deployment

The API and dashboard are independently deployable. See
[`DEPLOYMENT.md`](DEPLOYMENT.md) for step-by-step Render (API) + Streamlit Community
Cloud (dashboard) instructions and the included config files.

- **Dashboard:** _add Streamlit Cloud link after deploy_
- **API:** _add Render link after deploy_ (docs at `/docs`)

---

## License

MIT.
