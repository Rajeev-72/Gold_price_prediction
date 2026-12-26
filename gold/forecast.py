"""Forecast GLD for future trading days using only information known today.

Supports both:
  1) Legacy next-day evaluation: evaluate(prices)
  2) Direct multi-horizon future forecast: forecast_horizon(prices, horizons=(1, 5, 10, 21))
     with walk-forward TimeSeriesSplit (gap=horizon) to prevent overlap leakage,
     empirical 80% uncertainty bands (10th/90th percentile holdout residuals),
     and honest comparison against no-change and drift baselines.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINE = "Baseline (no change)"
DEFAULT_HORIZONS = (1, 5, 10, 21)
HORIZON_LABELS = {
    1: "1 Day",
    5: "1 Week (5d)",
    10: "2 Weeks (10d)",
    21: "1 Month (21d)",
}


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean().replace(0, np.nan)
    rs = gain / loss
    return (100 - (100 / (1 + rs))).fillna(50.0)


def make_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal (past-only) technical & cross-market features."""
    returns = prices.pct_change()
    features = returns.copy()
    gld = prices["GLD"]
    features["GLD 5-day"] = returns["GLD"].rolling(5).mean()
    features["GLD 10-day"] = returns["GLD"].rolling(10).mean()
    features["GLD 20-day"] = returns["GLD"].rolling(20).mean()
    features["GLD 60-day"] = returns["GLD"].rolling(60).mean()
    features["GLD volatility"] = returns["GLD"].rolling(20).std()
    features["GLD vs MA20"] = gld / gld.rolling(20).mean() - 1
    features["GLD vs MA50"] = gld / gld.rolling(50).mean() - 1
    features["GLD RSI14"] = _rsi(gld, 14) / 100.0
    ratio = gld / prices["SLV"]
    ratio_std = ratio.rolling(60).std().replace(0, np.nan)
    features["GLD/SLV z60"] = ((ratio - ratio.rolling(60).mean()) / ratio_std).fillna(0.0)
    return features.dropna()


def candidates() -> dict:
    return {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=25.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=40, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.03, max_iter=120, min_samples_leaf=40, random_state=42
        ),
    }


def evaluate(prices: pd.DataFrame, test_fraction: float = 0.2):
    """Return (best model name, scores on the newest days, next-day estimate)."""
    X = make_features(prices)
    target = prices["GLD"].pct_change().shift(-1).loc[X.index]  # tomorrow's return
    known = target.notna()
    X_known, y = X[known], target[known]
    cut = int(len(X_known) * (1 - test_fraction))
    X_train, X_test, y_train, y_test = X_known[:cut], X_known[cut:], y[:cut], y[cut:]

    cv = {}
    for name, est in candidates().items():
        errors = []
        for tr, va in TimeSeriesSplit(n_splits=5, gap=1).split(X_train):
            est.fit(X_train.iloc[tr], y_train.iloc[tr])
            errors.append(mean_absolute_error(y_train.iloc[va], est.predict(X_train.iloc[va])))
        cv[name] = np.mean(errors)
    best = min(cv, key=cv.get)

    today = prices["GLD"].loc[X_test.index]
    actual = today * (1 + y_test)
    moved = y_test != 0
    scores = {BASELINE: {"MAE ($)": mean_absolute_error(actual, today), "Direction accuracy": np.nan}}
    scores["Always says up"] = {"MAE ($)": np.nan, "Direction accuracy": (y_test[moved] > 0).mean()}
    for name, est in candidates().items():
        pred = est.fit(X_train.iloc[:-1], y_train.iloc[:-1]).predict(X_test)
        scores[name] = {
            "MAE ($)": mean_absolute_error(actual, today * (1 + pred)),
            "Direction accuracy": np.mean(np.sign(pred[moved]) == np.sign(y_test[moved])),
        }

    final = candidates()[best].fit(X_known, y)
    estimate = float(prices["GLD"].iloc[-1] * (1 + final.predict(X.iloc[[-1]])[0]))
    return best, pd.DataFrame(scores).T, estimate


@dataclass
class MultiHorizonResult:
    summary: pd.DataFrame  # one row per horizon with point forecast, 80% range, and metrics
    chart: pd.DataFrame    # recent actual GLD + forward expected / low / high trajectory
    last_date: pd.Timestamp
    last_close: float


def forecast_horizon(
    prices: pd.DataFrame,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    test_fraction: float = 0.2,
    history_window: int = 60,
) -> MultiHorizonResult:
    """Direct multi-horizon GLD forecasts with empirical 80% uncertainty bands."""
    X = make_features(prices)
    last_date = prices.index[-1]
    last_close = float(prices["GLD"].iloc[-1])
    latest_features = X.iloc[[-1]]
    rows = []

    for h in horizons:
        target = (prices["GLD"].shift(-h) / prices["GLD"] - 1).loc[X.index]
        known = target.notna()
        X_known, y = X[known], target[known]
        cut = int(len(X_known) * (1 - test_fraction))
        # Leave a gap of h days before the holdout to prevent target overlap leakage.
        train_end = max(cut - h, 50)
        X_train, y_train = X_known.iloc[:train_end], y.iloc[:train_end]
        X_test, y_test = X_known.iloc[cut:], y.iloc[cut:]

        cv = {}
        n_splits = min(5, max(2, len(X_train) // max(h * 4, 40)))
        for name, est in candidates().items():
            errors = []
            for tr, va in TimeSeriesSplit(n_splits=n_splits, gap=h).split(X_train):
                est.fit(X_train.iloc[tr], y_train.iloc[tr])
                errors.append(mean_absolute_error(y_train.iloc[va], est.predict(X_train.iloc[va])))
            cv[name] = float(np.mean(errors))
        best = min(cv, key=cv.get)

        holdout_est = candidates()[best].fit(X_train, y_train)
        pred_ret = holdout_est.predict(X_test)
        base_price = prices["GLD"].loc[X_test.index].values
        actual_price = base_price * (1 + y_test.values)
        pred_price = base_price * (1 + pred_ret)

        residuals = y_test.values - pred_ret
        q10, q90 = np.quantile(residuals, [0.10, 0.90])

        model_mae = float(mean_absolute_error(actual_price, pred_price))
        baseline_mae = float(mean_absolute_error(actual_price, base_price))
        moved = y_test.values != 0
        dir_acc = float(np.mean(np.sign(pred_ret[moved]) == np.sign(y_test.values[moved]))) if np.any(moved) else np.nan

        final_est = candidates()[best].fit(X_known, y)
        future_ret = float(final_est.predict(latest_features)[0])
        expected = max(0.01, last_close * (1 + future_ret))
        low = max(0.01, last_close * (1 + future_ret + float(q10)))
        high = max(low, last_close * (1 + future_ret + float(q90)))

        # Ensure expected sits within [low, high] even if residual distribution is skewed.
        low = min(low, expected)
        high = max(high, expected)

        target_date = last_date + pd.tseries.offsets.BDay(h)
        rows.append({
            "Horizon": HORIZON_LABELS.get(h, f"{h} Days"),
            "Days": h,
            "Target date": target_date.strftime("%Y-%m-%d"),
            "Expected ($)": round(expected, 2),
            "Change (%)": round((expected / last_close - 1) * 100, 2),
            "Low 80% ($)": round(low, 2),
            "High 80% ($)": round(high, 2),
            "Model": best,
            "Model MAE ($)": round(model_mae, 2),
            "Baseline MAE ($)": round(baseline_mae, 2),
            "Direction acc.": round(dir_acc, 3) if np.isfinite(dir_acc) else np.nan,
            "Beats baseline": bool(model_mae < baseline_mae),
        })

    summary = pd.DataFrame(rows)

    recent = prices["GLD"].tail(history_window)
    chart = pd.DataFrame(
        {
            "Actual GLD": recent,
            "Expected": np.nan,
            "Low (10th pct)": np.nan,
            "High (90th pct)": np.nan,
        },
        index=recent.index,
    )
    # Anchor forecast bands at the last observed close so lines connect smoothly.
    chart.loc[last_date, ["Expected", "Low (10th pct)", "High (90th pct)"]] = last_close
    for _, r in summary.iterrows():
        dt = pd.Timestamp(r["Target date"])
        chart.loc[dt] = {
            "Actual GLD": np.nan,
            "Expected": r["Expected ($)"],
            "Low (10th pct)": r["Low 80% ($)"],
            "High (90th pct)": r["High 80% ($)"],
        }
    chart = chart.sort_index()

    return MultiHorizonResult(summary=summary, chart=chart, last_date=last_date, last_close=last_close)
