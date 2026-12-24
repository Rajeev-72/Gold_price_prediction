"""Estimate GLD from today's market values.

Example:  python predict.py --spx 2725 --uso 14.4 --slv 15.5 --eurusd 1.18
Changes are measured from the last day in the data in use,
so use values close to that day's.
"""
import argparse

from gold import data, model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("spx", "uso", "slv", "eurusd"):
        parser.add_argument(f"--{name}", type=float, required=True)
    args = parser.parse_args()

    current = {"SPX": args.spx, "USO": args.uso, "SLV": args.slv, "EUR/USD": args.eurusd}
    if min(current.values()) <= 0:
        parser.error("all values must be greater than zero")

    prices = data.load()
    last = prices.iloc[-1]
    if any(abs(current[f] / last[f] - 1) > 0.05 for f in current):
        print("Warning: a value differs by more than 5% from the last day, so the estimate is unreliable.")

    result = model.train(prices)
    estimate = model.predict_price(result.model, last, current)
    print(f"Previous GLD close ({prices.index[-1]:%d %b %Y}): ${last['GLD']:.2f}")
    print(f"Estimated GLD:      ${estimate:.2f}")


if __name__ == "__main__":
    main()
