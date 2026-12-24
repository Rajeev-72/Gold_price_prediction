"""Download the latest prices into data/latest.csv:  python update_data.py"""
from gold import data


def main() -> None:
    prices = data.download()
    prices.to_csv(data.LATEST)
    print(f"Saved {len(prices)} days, up to {prices.index[-1]:%d %b %Y}, in {data.LATEST}")


if __name__ == "__main__":
    main()
