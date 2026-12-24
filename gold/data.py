"""Load and validate daily market data."""
from pathlib import Path

import pandas as pd

COLUMNS = ["GLD", "SPX", "USO", "SLV", "EUR/USD"]
DATASET = Path(__file__).resolve().parent.parent / "data" / "gld_2008_2018.csv"
MIN_ROWS = 500
LATEST = DATASET.parent / "latest.csv"
# column name -> Yahoo Finance ticker
TICKERS = {"GLD": "GLD", "SPX": "^GSPC", "USO": "USO", "SLV": "SLV", "EUR/USD": "EURUSD=X"}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Check columns, sort by date and drop unusable rows."""
    if "Date" in df.columns:
        df = df.set_index("Date")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    df = df[COLUMNS].apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")].dropna()
    df = df[(df > 0).all(axis=1)]
    if len(df) < MIN_ROWS:
        raise ValueError(f"Need at least {MIN_ROWS} complete rows, got {len(df)}")
    return df


def load(path=None) -> pd.DataFrame:
    """Use the updated data if update_data.py has been run, else the 2008-2018 file."""
    if path is None:
        path = LATEST if LATEST.exists() else DATASET
    return clean(pd.read_csv(path))


def download(start: str = "2008-01-01") -> pd.DataFrame:
    """Fetch daily closing prices from Yahoo Finance (completed days only)."""
    import yfinance as yf

    raw = yf.download(list(TICKERS.values()), start=start, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data. Try again later.")
    close = raw["Close"].rename(columns={t: c for c, t in TICKERS.items()})
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    return clean(close[close.index < today])
