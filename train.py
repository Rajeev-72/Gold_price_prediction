"""Train, compare the models and save the results:  python train.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from gold import data, model

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    prices = data.load()
    result = model.train(prices)
    table = pd.DataFrame(result.metrics).T.round(4)

    print(f"Data: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d} ({len(prices)} days)")
    print(f"Tested on: {result.test.index[0]:%Y-%m-%d} to {result.test.index[-1]:%Y-%m-%d}")
    print(f"Selected by walk-forward validation: {result.name}\n")
    print(table.to_string())

    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "metrics.csv")

    result.test.plot(figsize=(11, 5), title=f"GLD: actual vs estimated ({result.name})")
    plt.ylabel("USD per share")
    plt.tight_layout()
    plt.savefig(RESULTS / "actual_vs_estimated.png", dpi=120)
    plt.close()

    result.importance.sort_values().plot.barh(figsize=(7, 4), title="Which inputs matter")
    plt.tight_layout()
    plt.savefig(RESULTS / "feature_importance.png", dpi=120)
    plt.close()
    print(f"\nSaved table and charts in: {RESULTS}")


if __name__ == "__main__":
    main()
