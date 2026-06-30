# Deployment

The two services deploy independently. The **dashboard** is the reviewer-facing
artifact and is fully self-contained (it talks to `RiskService` directly); the
**API** is a separate, optional deployment that exposes the same engine over HTTP.

Both rely on committed artifacts — `artifacts/backtests.parquet` and
`data/cache/*.parquet` — so neither needs a live `yfinance` call at boot for the
default portfolio. (Only the dashboard's "Custom portfolio" tab fetches new tickers
on demand.)

---

## 0. Prerequisites

Push this repo to GitHub:

```bash
git remote add origin https://github.com/<you>/portfolio-risk-engine.git
git push -u origin main
```

---

## 1. Dashboard → Streamlit Community Cloud (free)

1. Go to **https://share.streamlit.io** and sign in with GitHub.
2. **Create app** → pick this repo, branch `main`, main file path
   **`dashboard/app.py`**.
3. Under **Advanced settings**, set **Python version 3.12**.
4. Deploy. Streamlit installs from `requirements.txt` automatically and reads
   `.streamlit/config.toml` for the theme.

First load takes ~30–60s (installing scientific libs + building the portfolio from
the committed cache). After that it is fast — the slow backtest is precomputed.

> If the build is memory-tight, you can trim `requirements.txt` to the dashboard's
> needs (it doesn't import `fastapi`/`uvicorn`), but the full file works on the 1GB
> Streamlit Cloud tier.

---

## 2. API → Render (free)

**Option A — Blueprint (uses `render.yaml`):**
1. Go to **https://render.com**, sign in with GitHub.
2. **New +** → **Blueprint** → select this repo. Render reads `render.yaml`,
   provisions a free web service, installs `requirements-api.txt`, and starts
   `uvicorn api.main:app`.
3. When live, open `https://<service>.onrender.com/docs` for the interactive API.

**Option B — manual web service:**
- Build command: `pip install -r requirements-api.txt`
- Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
- Health check path: `/health`
- Environment variable: `PYTHON_VERSION = 3.12.7`

> **Free-tier note:** Render free instances sleep after ~15 min idle; the first
> request after sleeping cold-starts in ~50s. Fine for a demo; mention it to
> reviewers or upgrade to a paid instance to keep it warm.

Smoke-test once live:
```bash
curl https://<service>.onrender.com/health
curl https://<service>.onrender.com/backtest/Parametric-Normal
```

---

## 3. (Optional) Point the dashboard at the deployed API

By default the dashboard runs the engine in-process (most reliable). If you instead
want it to consume the HTTP API, that is a small change — add an HTTP client in
`dashboard/app.py` and read an `API_URL` env var — but it is not required and adds a
cold-start dependency. The recommended setup is: dashboard standalone on Streamlit
Cloud, API as a separate showcase on Render.

---

## 4. Refreshing the data

The committed cache/artifacts are a point-in-time snapshot. To roll them forward:

```bash
rm data/cache/*.parquet
python scripts/precompute.py     # re-fetches prices, re-runs the backtest (~2 min)
git add -f data/cache/*.parquet artifacts/backtests.parquet
git commit -m "chore: refresh market data + backtest artifact"
git push
```

Both hosts redeploy automatically on push.
