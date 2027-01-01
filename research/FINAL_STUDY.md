# StockSense AI • Forecasting the next NSE close

The study asks whether a CNN-LSTM lowers next-session closing price error compared with repeating the last close. The previous close is hard to beat. Only two trained candidates qualified, and their margins were small. Directional accuracy remains close to chance. The [direct-price paper study](PRICE_STUDY.md) is a separate experiment.

## Rolling results through 1 January 2027

All errors are mean absolute errors in rupees per share. The CNN-LSTM column is the main return-based network. Coverage measures how often the actual close fell within a nominal 80% range.

| Stock | Sessions | Selected | Selected MAE | Prior close MAE | CNN-LSTM MAE | Direction | Coverage |
|---|---:|---|---:|---:|---:|---:|---:|
| Ather | 90 | Previous close | 34.733 | 34.733 | 35.436 | No call | 81.1% |
| HDFC Bank | 600 | Price CNN-LSTM | 7.996 | 8.004 | 8.063 | 51.2% | 80.7% |
| ICICI Bank | 600 | Previous close | 12.267 | 12.267 | 12.370 | No call | 80.2% |
| Infosys | 600 | XGBoost | 18.599 | 18.665 | 18.683 | 48.7% | 78.0% |
| Reliance | 600 | Previous close | 13.307 | 13.307 | 13.327 | No call | 79.0% |
| TCS | 600 | Previous close | 34.217 | 34.217 | 34.625 | No call | 77.8% |

HDFC Bank beat persistence in three of five blocks. It called down 546 times in 600 predictions. Infosys won four blocks and called up 496 times. Their balanced direction scores were 49.97% and 50.22%. Neither supports a dependable directional signal. Comparing eleven methods on the same blocks used to select the winner can inflate the apparent improvement.

## Design and audit

```mermaid
flowchart LR
  Yahoo -->|5 minute bars| Chart
  Yahoo -->|Completed daily bars| Validation
  Validation --> Features --> Selection[Fixed selected estimator]
  Selection --> Recorder[Pre-open recorder]
  Recorder --> Ledger[Append-only event files]
  Validation -->|Verified target close| Ledger
  Ledger --> API --> Dashboard
  Reports[Rolling reports] --> Dashboard
```

- The committed Yahoo snapshots cover up to twelve years. Ather has shorter history. Each report lists exclusions, exact dates, window counts and split boundaries. Stock and Nifty inputs align by session. A missing feature excludes the window. Corporate actions and retrospective feed revisions can affect historical results.
- Each expanding training block has a following validation block of 100 sessions and a test block of 120. Ather uses 30 and 30. All methods use matched dates. Scalers fit training data only. Windows end before the target. Later predictions may use earlier observed closes from the same block.
- The main network processes 30 sessions of 16 features with a convolution and LSTM. Neural runs average seeds 17, 42 and 73, with Adam, dropout and validation stopping within eight epochs. The price variant learns the rupee change from OHLCV and MA20, then adds the last close. The archived paper model directly predicts a price. Research also shows LSTM, attention, longer windows, Huber loss, reduced inputs, Ridge and XGBoost.
- The lowest MAE wins among candidates beating the baseline overall and in more than half the folds. Forecast returns must have standard deviation above 0.0001 and at least 5% each up and down. These are screening choices. Direction accuracy does not determine rank. Raw simulation scores count exact sign matches including flat. The dashboard treats persistence as no directional call.
- Each fold estimates a range from the 80th percentile of absolute validation errors divided by the preceding close. Final training reserves separate stopping and range calibration samples. Coverage varies and future errors can exceed the range.
- The recorder saves a single issued event per symbol and target, then appends an outcome after 16:00 IST if the dates and price basis agree. January 4 forecasts issued under the earlier version remain unchanged. Only settled records with the active model hash contribute to current performance. Git history makes changes reviewable. The files are not tamper-proof.

## Five-minute defense

Open [the slides](../frontend/public/defense.html) in a browser with arrow keys. The file also works offline. Run the local app using the [README](../README.md). With no feed, use dated snapshots and downloaded reports.

1. **First minute.** Choose TCS, switch between daily and intraday charts, and point out bar time and feed delay. Daily close and the last intraday trade can differ.
2. **Second minute.** Open History → Recorded. Match the target to the quote, timestamp, model hash and inputs. Show the CSV. Pending rows have no accuracy score.
3. **Third minute.** Inspect daily closes. Switch to Infosys → Simulation and filter rows where the prediction lost to persistence.
4. **Fourth minute.** Compare the main model with the no-index and core-input variants. Open the research archive to explain the paper method.
5. **Final minute.** Explain the modest margins, directional imbalance and why the next evaluation must use fresh recorded forecasts.

## Viva questions

**Why use a baseline?** A price that changes little can yield small percentage errors even when a model learns no useful movement. The previous close tests that possibility.

**Would a GPU improve reliability?** It can accelerate experiments. More independent observations and out-of-sample evidence matter for reliability. Freeze the model during the jury period and review each settled miss.

**Can someone reproduce the findings?** Run [the notebook](../notebooks/StockSense_Final.ipynb) or the local commands in the README. The trainer resumes complete folds with matching code and data digests. Hardware and dependency differences can move small margins. Run scripts/check_release.py to recalculate ledger MAE and verify artifact hashes. Keep any rerun in a separate checkout so issued forecasts remain traceable.
