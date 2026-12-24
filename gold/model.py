"""Features, time-aware evaluation and prediction.

The model predicts GLD's daily *return* from the same day's returns of related
markets, then converts it to a price: previous GLD close x (1 + return).
Predicting returns lets the price go beyond the range seen in training, which a
tree model trained directly on price levels cannot do.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

FEATURES = ["SPX", "USO", "SLV", "EUR/USD"]
BASELINE = "Baseline (no change)"


def candidates() -> dict:
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=10, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.03, max_iter=200, random_state=42
        ),
    }


def make_returns(prices: pd.DataFrame):
    returns = prices.pct_change().dropna()
    return returns[FEATURES], returns["GLD"]


def score(actual_price, predicted_price, actual_ret, predicted_ret) -> dict:
    moved = actual_ret != 0
    calls_direction = np.any(predicted_ret != 0)  # the baseline never does
    return {
        "MAE ($)": float(mean_absolute_error(actual_price, predicted_price)),
        "RMSE ($)": float(np.sqrt(mean_squared_error(actual_price, predicted_price))),
        "R2 (returns)": float(r2_score(actual_ret, predicted_ret)),
        "Direction accuracy": float(np.mean(np.sign(predicted_ret[moved]) == np.sign(actual_ret[moved])))
        if calls_direction else np.nan,
    }


@dataclass
class Result:
    name: str
    model: object
    cv_mae: dict  # walk-forward error on returns, used to choose the model
    metrics: dict  # hold-out scores for every model and the baseline
    test: pd.DataFrame  # actual and predicted price on the hold-out period
    importance: pd.Series


def train(prices: pd.DataFrame, test_fraction: float = 0.2) -> Result:
    """Choose a model on the past, then score it once on the most recent data."""
    X, y = make_returns(prices)
    cut = int(len(X) * (1 - test_fraction))
    X_train, X_test, y_train, y_test = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

    cv_mae = {}
    for name, est in candidates().items():
        errors = []
        for tr, va in TimeSeriesSplit(n_splits=5).split(X_train):
            est.fit(X_train.iloc[tr], y_train.iloc[tr])
            errors.append(mean_absolute_error(y_train.iloc[va], est.predict(X_train.iloc[va])))
        cv_mae[name] = float(np.mean(errors))
    best = min(cv_mae, key=cv_mae.get)

    previous = prices["GLD"].shift(1).loc[X_test.index]
    actual = prices["GLD"].loc[X_test.index]
    test = pd.DataFrame({"Actual": actual})
    metrics = {BASELINE: score(actual, previous, y_test, np.zeros(len(y_test)))}
    for name, est in candidates().items():
        pred = est.fit(X_train, y_train).predict(X_test)
        metrics[name] = score(actual, previous * (1 + pred), y_test, pred)
        if name == best:
            test["Predicted"] = previous * (1 + pred)

    # final model uses all data; the scores above come from train-only fits
    model = candidates()[best].fit(X, y)

    from sklearn.inspection import permutation_importance

    holdout = candidates()[best].fit(X_train, y_train)
    imp = permutation_importance(holdout, X_test, y_test, n_repeats=5, random_state=42)
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)
    return Result(best, model, cv_mae, metrics, test, importance)


def predict_price(model, previous: pd.Series, current: dict) -> float:
    """Estimate GLD given previous closes and new values of the other markets."""
    row = pd.DataFrame([{f: current[f] / previous[f] - 1 for f in FEATURES}])
    return float(previous["GLD"] * (1 + model.predict(row)[0]))
