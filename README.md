# Gold Price Estimation & Future Forecast (GLD)

[![CI](https://github.com/Rajeev-72/Gold_price_prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Rajeev-72/Gold_price_prediction/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://goldpriceprediction-6zpgmuuuuut5xshs5v2hsk.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Estimates **GLD** (SPDR Gold Shares ETF, USD per share) from same-day moves in
the S&P 500, oil (USO), silver (SLV) and EUR/USD, and forecasts **future trading days (1 day, 1 week, 2 weeks, 1 month)** with empirical 80% uncertainty bands.

Includes an interactive **Streamlit web app** (`app.py`) with **Live Market Quotes** (plus an approximate India ₹/10g reference from `GC=F` & `USDINR=X`), CLI scripts, walk-forward validation, GitHub Actions CI, and `pytest` unit tests.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py    # Interactive web app
```

Or run the CLI scripts directly:
```bash
python update_data.py   # optional: latest prices from Yahoo Finance
python train.py
python forecast.py
python predict.py --spx 2725 --uso 14.4 --slv 15.5 --eurusd 1.18
pytest -v
```

## Method
- Predicts the daily **return**, then applies it to the previous close (allowing estimates beyond the training range).
- Compares Linear Regression, Random Forest and Gradient Boosting against a no-change baseline.
- Selects the model by walk-forward validation (`TimeSeriesSplit`); tests on the newest 20% of days (never shuffled).

## Results (tested April 2016 to May 2018)
| Model | MAE ($) | R2 (returns) | Direction accuracy |
|---|---|---|---|
| Baseline (no change) | 0.73 | 0.00 | n/a |
| **Linear Regression (selected)** | **0.41** | **0.67** | **82%** |
| Random Forest | 0.42 | 0.63 | 82% |
| Gradient Boosting | 0.41 | 0.67 | 83% |

## Next-day forecast
`forecast.py` uses returns known today to forecast the next GLD close. On the 2008–2018 data it
did **not** beat the baseline:

| Model | MAE ($) | Direction accuracy |
|---|---|---|
| Baseline (no change) | 0.73 | n/a |
| Ridge Regression (selected) | 0.74 | 49% |
| Random Forest | 0.74 | 47% |

Daily gold moves are very hard to predict from past prices alone.

## Data
`data/gld_2008_2018.csv`, 2,290 days, from
<https://github.com/rep021/Gold-Prices-Prediction>.

## Deploy
Push this repo to GitHub and connect `app.py` on [Streamlit Community Cloud](https://share.streamlit.io).

## Limitations
The included data ends in 2018 and has some suspicious one-day jumps. `update_data.py` (or the sidebar button in `app.py`)
downloads newer data, and scores will then differ from those above. Not financial advice.
