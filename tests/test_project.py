import numpy as np
import pandas as pd
import pytest

from gold import data, forecast, model


@pytest.fixture(scope="module")
def prices():
    """Synthetic data, for testing the code only."""
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, (900, 4))
    gld = 0.6 * r[:, 2] + 0.2 * r[:, 3] + rng.normal(0, 0.003, 900)
    returns = np.column_stack([gld, r])
    return pd.DataFrame(
        100 * np.cumprod(1 + returns, axis=0),
        columns=data.COLUMNS,
        index=pd.bdate_range("2020-01-01", periods=900, name="Date"),
    )


@pytest.fixture(scope="module")
def result(prices):
    return model.train(prices)


def test_clean_rejects_missing_column(prices):
    with pytest.raises(ValueError, match="Missing"):
        data.clean(prices.drop(columns="SLV"))


def test_clean_sorts_and_drops_bad_rows(prices):
    messy = prices.iloc[::-1].copy()
    messy.iloc[0, 0] = np.nan
    cleaned = data.clean(messy.reset_index())
    assert cleaned.index.is_monotonic_increasing and len(cleaned) == len(prices) - 1


def test_holdout_is_after_training_and_beats_baseline(prices, result):
    assert result.test.index[0] > prices.index[int(len(prices) * 0.7)]
    assert result.metrics[result.name]["MAE ($)"] < result.metrics[model.BASELINE]["MAE ($)"]


def test_estimate_can_exceed_training_range(prices, result):
    previous = prices.iloc[-1] * 10
    estimate = model.predict_price(result.model, previous, previous.to_dict())
    assert estimate == pytest.approx(previous["GLD"], rel=0.02)
    assert estimate > prices["GLD"].max()


def test_forecast_uses_no_future_data(prices):
    full = forecast.make_features(prices)
    early = forecast.make_features(prices.iloc[:600])
    pd.testing.assert_frame_equal(full.loc[early.index], early)


def test_forecast_runs(prices):
    best, scores, estimate = forecast.evaluate(prices)
    assert best in scores.index and estimate > 0


def test_estimate_inr_per_10g():
    inr = data.estimate_inr_per_10g(2000.0, 84.0)
    assert inr == pytest.approx((2000.0 / 31.1034768) * 10.0 * 84.0, rel=1e-6)
    landed = data.estimate_inr_per_10g(2000.0, 84.0, import_duty_pct=15.0, gst_pct=3.0)
    assert landed == pytest.approx(inr * 1.15 * 1.03, rel=1e-6)
    with pytest.raises(ValueError):
        data.estimate_inr_per_10g(-10, 84.0)


def test_us_market_hours_check():
    from datetime import datetime, timezone

    # Wednesday 15:00 UTC = 10:00 EST (open)
    assert data.is_us_market_open(datetime(2026, 1, 14, 15, 0, tzinfo=timezone.utc)) is True
    # Saturday 15:00 UTC (closed)
    assert data.is_us_market_open(datetime(2026, 1, 17, 15, 0, tzinfo=timezone.utc)) is False


def test_multi_horizon_forecast_bands(prices):
    mh = forecast.forecast_horizon(prices, horizons=(1, 5, 10))
    assert list(mh.summary["Days"]) == [1, 5, 10]
    for _, row in mh.summary.iterrows():
        assert row["Low 80% ($)"] <= row["Expected ($)"] <= row["High 80% ($)"]
        assert row["Expected ($)"] > 0
        assert row["Baseline MAE ($)"] > 0
    assert len(mh.chart) >= 60
