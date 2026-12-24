"""Forecast the next trading day's GLD close:  python forecast.py"""
from pathlib import Path

from gold import data, forecast


def main() -> None:
    prices = data.load()
    best, scores, estimate = forecast.evaluate(prices)
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    scores.round(4).to_csv(results / "forecast_metrics.csv")

    print(scores.round(4).to_string())
    print(f"\nLast close ({prices.index[-1]:%d %b %Y}): ${prices['GLD'].iloc[-1]:.2f}")
    print(f"{best} forecast for the next trading day: ${estimate:.2f}")
    if scores.loc[best, "MAE ($)"] >= scores.loc[forecast.BASELINE, "MAE ($)"]:
        print("Note: this is NOT more accurate than assuming no change. Do not rely on it.")


if __name__ == "__main__":
    main()
