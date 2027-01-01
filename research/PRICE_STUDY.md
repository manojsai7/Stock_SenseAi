# Can a CNN-LSTM improve on yesterday’s close?

## Jury walkthrough

1. Open **Market** and select TCS. Point out the observation date, the next session and the forecast error. The last completed close on 1 January 2027 was ₹2,506. The new model estimated ₹2,506.64 for 4 January. Its average test miss was ₹34.24. A 64-paise projected rise provides little evidence of direction.
2. Switch to **Backtest**. Hover over a large price change. Check the predicted close against the actual close in the table. The historical estimates were generated retrospectively with frozen weights and earlier inputs.
3. Open **Compare**. Read the previous-close row first. Select Infosys and then HDFC Bank to show how a small improvement on one stock can disappear on another.
4. Open **Method** and point to the input window, split dates and validation curve. Select **2019–24 study** for the paper-period experiment. Explain why Ather has no observations in that period.
5. Return to Market and switch between line and candle views. Show how MA20 smooths the prices and how volume changes around large moves. A moving average describes history and cannot establish why a price moved.

## Research question and method

H. Karthikeyan and S. Prabhu Rajan, *Stock Price Prediction Using a CNN-LSTM Based Deep Learning Approach*, IJMDES 5(5), May 2026, describe daily OHLCV, MA20, Min–Max normalization, convolution, pooling, LSTM, dense next-close regression, Adam, MSE and Plotly. We implement that pipeline with documented choices for NSE equities. The original study does not specify enough details for exact numerical replication.

We used Yahoo Finance daily split-adjusted OHLC prices and volume. These are price changes without dividend reinvestment. We retained exchange-local dates, removed invalid or zero-volume rows, checked split events and flagged absolute one-day changes exceeding 20% for review. The updated five long series excluded 18 March 2025 and 15 January 2026. Ather excluded 15 January 2026. Missing observations are not interpolated. Each training example uses the preceding 30 valid observations. The first 19 rows supply MA20 history. Forecast evaluation is conditional on available data. Corporate-action adjustments can be revised by the vendor.

The chronological split uses approximately 70% for training, 15% for validation and 15% for testing by target date. Feature Min–Max parameters use the training period alone. A 32-filter width-three convolution and two-step max pooling feed a 24-unit LSTM, dropout of 0.15 and 12-unit ReLU layer. We added a skip connection from the last scaled close to the linear output so the network can learn a correction. The supervised target and loss remain the scaled next close and its squared error. This helps when the price level moves outside the training range. It offers no assurance against regime shifts.

Training used seed 42, Adam at 0.001, batches of 64 and up to 24 epochs. Validation loss selects the weights with patience five. The standalone LSTM uses the same skip connection without convolution or pooling. Five-neighbor KNN uses the flattened, scaled inputs. The previous-close benchmark assumes zero price change. The chronological test is held out from weight selection for this run. The team has seen overlapping historical periods in other experiments. Treat this as exploratory evidence.

## Updated test results through 1 January 2027

| Stock | Sessions | Previous-close MAE ₹ | CNN-LSTM MAE ₹ | RMSE ₹ | MAPE | Direction correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reliance | 289 | 13.653 | 13.642 | 19.37 | 1.01% | 53.98% |
| Infosys | 289 | 18.207 | 18.139 | 24.57 | 1.47% | 56.06% |
| TCS | 289 | 34.174 | 34.236 | 47.26 | 1.37% | 45.67% |
| HDFC Bank | 289 | 8.697 | 8.796 | 11.64 | 1.09% | 42.56% |
| ICICI Bank | 289 | 14.116 | 14.131 | 19.03 | 1.01% | 49.48% |
| Ather Energy | 55 | 34.095 | 34.299 | 50.03 | 1.88% | 50.91% |

The five longer series have 1,348 training targets, 289 validation targets and 289 test targets starting 30 October 2025. Ather starts on 6 May 2025 and has 254, 54 and 55 targets respectively. Its test begins 13 October 2026. All scores use unrounded outputs. The dashboard rounds rupees to two decimals.

## Separate 2019–24 experiment

| Stock | Previous-close MAE ₹ | KNN MAE ₹ | LSTM MAE ₹ | CNN-LSTM MAE ₹ |
| --- | ---: | ---: | ---: | ---: |
| Reliance | 14.112 | 275.347 | 14.209 | 14.168 |
| Infosys | 17.419 | 86.748 | 17.433 | 17.435 |
| TCS | 38.283 | 374.981 | 38.359 | 38.470 |
| HDFC Bank | 7.709 | 43.458 | 7.744 | 7.691 |
| ICICI Bank | 10.876 | 293.447 | 10.835 | 10.830 |

Each experiment uses 1,002 training targets, 215 validation targets and 215 test targets. KNN predicts within the range of its training targets, which makes it vulnerable to changes in price level. Each of the eleven reports includes loss curves, MSE, MAE, RMSE, MAPE, direction scores and the complete ledger.

## Conclusion and limits

The CNN-LSTM improved MAE on two of six updated series and two of five paper-period series. The improvements are small. The data do not establish consistent superiority, profitable trading or dependable directional signals. Price levels often track closely even when the direction is wrong. The [prospective record](ACCOUNTABILITY.md) begins with the 4 January 2027 target. Use Records to check actual pre-session predictions and any unresolved outcomes. The existing EXP-06 log belongs to different models and cannot establish this model’s live accuracy.
