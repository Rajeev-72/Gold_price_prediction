"""Forecast GLD for the next trading day using only information known today."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINE = "Baseline (no change)"


def make_features(prices: pd.DataFrame) -> pd.DataFrame:
    returns = prices.pct_change()
    features = returns.copy()
    features["GLD 5-day"] = returns["GLD"].rolling(5).mean()
    features["GLD 20-day"] = returns["GLD"].rolling(20).mean()
    features["GLD volatility"] = returns["GLD"].rolling(20).std()
    return features.dropna()


def candidates() -> dict:
    return {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=50, random_state=42, n_jobs=-1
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
