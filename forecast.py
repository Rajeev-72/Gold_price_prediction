"""Forecast GLD for future trading days (1d, 5d, 10d, 21d):  python forecast.py"""
from pathlib import Path

from gold import data, forecast


def main() -> None:
    prices = data.load()
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)

    best, scores, estimate = forecast.evaluate(prices)
    scores.round(4).to_csv(results / "forecast_metrics.csv")

    print("=== Next-Day Evaluation ===")
    print(scores.round(4).to_string())
    print(f"\nLast close ({prices.index[-1]:%d %b %Y}): ${prices['GLD'].iloc[-1]:.2f}")
    print(f"{best} forecast for next trading day: ${estimate:.2f}")
    if scores.loc[best, "MAE ($)"] >= scores.loc[forecast.BASELINE, "MAE ($)"]:
        print("Note: next-day model did NOT beat the no-change baseline.")

    print("\n=== Multi-Horizon Future Forecast (with 80% uncertainty range) ===")
    mh = forecast.forecast_horizon(prices)
    mh.summary.to_csv(results / "multi_horizon_forecast.csv", index=False)
    print(mh.summary.to_string(index=False))
    print(f"\nSaved CSVs in: {results}")
    print("Disclaimer: educational project only, not financial advice.")


if __name__ == "__main__":
    main()
