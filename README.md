# StockSense AI

A next-session close study for six NSE stocks. The CNN-LSTM is the main research question. The dashboard displays one forecast per session and keeps every issued price intact.

[Dashboard](https://stock-sense-ai-phi.vercel.app/) · [Hugging Face](https://huggingface.co/spaces/legitmaster/stocksense-ai) · [Final results and viva](research/FINAL_STUDY.md) · [Defense slides](https://stock-sense-ai-phi.vercel.app/defense.html) · [Colab](https://colab.research.google.com/github/manojsai7/Stock_SenseAi/blob/master/notebooks/StockSense_Final.ipynb)

- **Market** shows five-minute bars, feed freshness, daily quotes and one next close. Watchlist preferences stay in this browser.
- **History** separates recorded forecasts, rolling simulations and daily closes. Inspect each record and export outcomes as CSV.
- **Research** compares eleven candidates and keeps the [original direct-price experiment](research/PRICE_STUDY.md) in the archive.

Two trained models qualified, with historical error reductions below 0.4%. Four stocks use the previous close. Live predictive accuracy remains unproven.

## Run locally

Use Python 3.11–3.13 and Node 20 or later. From the repository root on Windows with uv installed, run:

```powershell
uv venv --python 3.13 .venv
uv pip install -r requirements-test.txt playwright
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
.venv/Scripts/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/. For frontend development run `npm run dev --prefix frontend` in a second terminal. Vite proxies /api to port 8000. The packaged models work without retraining. On first launch TensorFlow imports may take time.

## Architecture

```text
React / Vite on Vercel
  ├─ Dated dashboard snapshots and downloadable evaluation reports
  └─ /api → FastAPI mounted with Gradio on Hugging Face
       ├─ Daily Yahoo chart → validated candles → price + MA20 + volume
       ├─ Completed sessions → selected estimator → next close in INR
       └─ Saved evaluations and isolated earlier research services
```

The dashboard requests /forecast/{symbol}. The legacy price experiment uses `pipeline_version=cnn-lstm-price-v1`. Unversioned older prediction calls retain their original behavior. The existing EXP-05 and EXP-06 studies, slides and release notes describe the earlier return-model system. Their results and logs stay separate. See the [archived README](https://github.com/manojsai7/Stock_SenseAi/blob/e444449/README.md) for earlier workflows.

| GET route under /api | Purpose |
| --- | --- |
| /system/health and /system/ready | Process health, artifact coverage and observed feed sources |
| /market/overview and /market/{symbol}/candles?period=1D | Watchlist and delayed bars |
| /forecast/{symbol} | Issued estimate or labelled provisional estimate |
| /forecast/{symbol}/history?inputs=true | Recorded predictions and evidence |
| /forecast/{symbol}/performance | Recorded and simulated statistics |
| /research/{symbol} | Rolling validation report and per-date results |
| /stocks | Available symbols and price forecast support |
| /dashboard/{symbol} | Shared daily series, quote, data age and section availability |
| /predictions/{symbol}/latest?pipeline_version=cnn-lstm-price-v1 | Next close, completed input date and benchmark |
| /predictions/{symbol}/records?inputs=true | Pre-session estimates, original input rows and settled outcomes. Omit inputs to get the summary and records without input windows |
| /predictions/{symbol}/verification?pipeline_version=cnn-lstm-price-v1&limit=45 | Recent historical test rows |
| /models/{symbol}/metrics?pipeline_version=cnn-lstm-price-v1&study=current | Entire report. Use study=paper for the separate historical run |
| /predictions/{symbol}/multi-model | Earlier V1 and V3 forecasts |

The chart and prediction share a 45-second per-symbol cache. If Yahoo is unavailable, the API uses dated history. Inference requires the latest completed session. The browser labels saved examples and retries temporary network or gateway failures for up to 90 seconds. Refresh the NSE calendar before 2028 and when the exchange announces special sessions. The 2027 regular-market calendar uses [NSE/CMTR/78111](https://nsearchives.nseindia.com/content/circulars/CMTR78111.pdf).

## Reproduce and validate

To reproduce the rolling study, install torch==2.8.0 in the test environment and run `python -m scripts.train_study`. Use the committed data. The commands below retrain the archived direct-price model. To collect a new release, run `node scripts/price_data.mjs` after market close in a separate working copy. Check corporate actions and data exclusions before training. This replaces the price snapshots. The other studies are independent.

```powershell
.venv/Scripts/python -m scripts.train_price
.venv/Scripts/python -m scripts.pack_demo
.venv/Scripts/python scripts/check_release.py
.venv/Scripts/python -m pytest -q --disable-warnings
npm.cmd run build --prefix frontend
```

Restart the server after changing artifacts. Then run `python scripts/smoke_price.py http://127.0.0.1:8000` and `python scripts/browser_check.py http://127.0.0.1:8000` in the same environment with Chrome installed. The first checks all six forecast and report contracts. The second uses Playwright with injected outages. Repeat both with the deployed URL.

## Deployment

Vercel builds the frontend from the repository root. Leave VITE_API_BASE_URL unset to use vercel.json rewrites. GitHub Actions syncs master to the Gradio Space with HF_SPACE_REPO and HF_TOKEN after the release check. The Dockerfile is an alternative local full-stack build. The scheduled GitHub job owns historical EXP-06 shadow logging. Only enable RUN_SHADOW_WORKER=1 when explicitly running the separate worker.

After publishing, check the GitHub sync job, Space runtime, readiness of all six stocks and browser smoke tests. For rollback restore the last verified code, model, report and snapshot set together and redeploy both hosts. The pre-upgrade reference is e444449.

Data supplied by Yahoo Finance. Charts use [TradingView Lightweight Charts](https://www.tradingview.com/) and Plotly. The rolling study uses PyTorch, scikit-learn and XGBoost. The archive uses TensorFlow and Keras.
