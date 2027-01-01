# Forecast accountability audit

**Scope.** Six NSE equities using cnn-lstm-price-v1. The audit started on 1 January 2027 at repository revision 74a41b6. Opening snapshot and evaluation results remain separate.

## Findings and controls

| Finding | Impact | Implemented control |
| --- | --- | --- |
| The price verification endpoint returned only held-out rows | Historical performance could be mistaken for a real forecast record | Records has a separate prospective API. Backtest labels simulations and exposes wrong-direction and worse-than-baseline filters |
| Only older Reliance experiments had a scheduled log | No durable evidence for the primary six-stock model | A separate workflow saves one forecast per stock and target in Git. Web requests never create records |
| The displayed estimate could be recomputed on refresh | Later data could obscure what was shown before the session | Preserve the first issue, its 30 input rows, original close, retrieval and inference timestamps, model file hash and train/validation cutoffs. Show a discrepancy link for a changed forecast |
| Cached prices could be confused with new observations | An outage or an old example might look current | Cached data cannot issue or settle a forecast. The market card dates saved examples and labels past targets |
| Missing outcomes could inflate scores | Skipping poor or missing sessions would hide coverage | Show pending, overdue and missed sessions. Exclude unsettled rows from metrics and keep the date gap visible |
| Model updates can change expected errors | Scores from different releases could blend together | Summary scores include only records matching the active model file hash. Archived results remain inspectable |
| Revised historical prices can change the comparison basis | A split could create a fictitious large error | Hold settlement if the source’s previous close differs from the recorded value by more than approximately one paisa. Review the corporate action and source data first |

## First recorded estimates

Recorded after the 1 January 2027 close for **4 January 2027**, before the target session. These are the original rupee estimates. See Records for current outcomes.

| Symbol | Previous close | Forecast |
| --- | ---: | ---: |
| TCS | 2506.00 | 2506.64 |
| RELIANCE | 1230.70 | 1230.80 |
| INFY | 1074.00 | 1073.42 |
| HDFCBANK | 842.50 | 843.10 |
| ICICIBANK | 1627.40 | 1627.97 |
| ATHERENERG | 2104.00 | 2108.93 |

## How to check a forecast

1. Open Market, select the stock and follow **View record**. Compare the target date and previous close with the market card. The live estimate can be recomputed. Only the recorded forecast is scored.
2. Expand **Audit details and raw inputs**. The file history shows when the record reached GitHub. The JSON link shows the exact model inputs. Compare the generated time, source timestamp and commit time with the pre-market deadline. Git history provides a review trail. Repository maintainers can change history, so this is not an independent timestamp authority.
3. After the target session, open Records again and check the actual price. Export CSV for the original issue, result, errors and model identity. Each symbol has its own file under data/price_records. An issued event and its settlement share the target date.
4. Compare the error with the forecast obtained by carrying the previous close forward. A win requires strictly smaller absolute error. Ties stay separate. Positive signed error means overprediction. MAPE divides absolute error by the actual close. Direction compares signs relative to the same previous close, including flat. Prospective scores use published prices rounded to paise. Backtest uses full precision.

## Operations and limitations

The **Record price forecasts** workflow runs weekdays at 16:40 and 19:40 IST, with manual dispatch available. Scheduled starts may be delayed. New issues require a fresh completed-session Yahoo Finance observation from 16:00 IST onward and a timestamp before 09:00 IST on the target day. An intraday view without a matching record remains an unrecorded estimate. The first monitored session is 4 January 2027. Missing dates are counted when their recording deadline passes.

Settlement uses only the matching daily candle retrieved after 16:00 IST. Both values come from the same vendor. No independent exchange-price reconciliation is claimed. The first valid observation is kept and later vendor revisions do not rewrite the result. Read the scheduled logs for outages, unresolved dates or price basis changes. Successful records for other symbols are preserved. Never invent an outcome or recreate a missed estimate retrospectively. Changes in exchange schedules require updating the calendar before the affected sessions.

**Verification.** Run `python -m pytest tests/test_price_records.py -q` for model replay, cutoff, duplicate, missing-session, corruption, old-model, price-revision and settlement tests. Settlement simulations use temporary directories. Run `python scripts/check_release.py` for the artifact and record checks, then the browser and API checks from README. The read-only endpoint is `GET /api/predictions/TCS.NS/records?inputs=true`. Only the scheduled recorder should append events during normal operation.
