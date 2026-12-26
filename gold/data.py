"""Load and validate daily market data, plus optional live intraday quotes."""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

COLUMNS = ["GLD", "SPX", "USO", "SLV", "EUR/USD"]
DATASET = Path(__file__).resolve().parent.parent / "data" / "gld_2008_2018.csv"
MIN_ROWS = 500
LATEST = DATASET.parent / "latest.csv"
# column name -> Yahoo Finance ticker
TICKERS = {"GLD": "GLD", "SPX": "^GSPC", "USO": "USO", "SLV": "SLV", "EUR/USD": "EURUSD=X"}
GRAMS_PER_TROY_OUNCE = 31.1034768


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


def is_stale(path: Path, max_age_hours: float = 12.0) -> bool:
    """Return True if file does not exist or is older than max_age_hours."""
    if not path.exists():
        return True
    age_seconds = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
    return age_seconds > max_age_hours * 3600


def load_or_refresh(max_age_hours: float = 12.0) -> tuple[pd.DataFrame, str]:
    """Load fresh Yahoo Finance data automatically, falling back gracefully offline."""
    if not is_stale(LATEST, max_age_hours):
        return load(LATEST), "data/latest.csv (Yahoo Finance)"
    try:
        latest = download()
        latest.to_csv(LATEST)
        return latest, "Yahoo Finance (auto-updated)"
    except Exception:
        if LATEST.exists():
            return load(LATEST), "data/latest.csv (cached)"
        return load(DATASET), "data/gld_2008_2018.csv (offline fallback)"


def download(start: str = "2008-01-01") -> pd.DataFrame:
    """Fetch daily closing prices from Yahoo Finance (completed days only)."""
    import yfinance as yf

    raw = yf.download(list(TICKERS.values()), start=start, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data. Try again later.")
    close = raw["Close"].rename(columns={t: c for c, t in TICKERS.items()})
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    return clean(close[close.index < today])


def estimate_inr_per_10g(
    gold_usd_per_oz: float,
    usd_inr: float,
    import_duty_pct: float = 0.0,
    gst_pct: float = 0.0,
) -> float:
    """Convert international spot gold (USD/oz) to approximate INR per 10g.

    Defaults to raw international spot (0% duty, 0% GST). Pass import_duty_pct
    and gst_pct to estimate landed Indian retail bullion price.
    """
    if gold_usd_per_oz <= 0 or usd_inr <= 0:
        raise ValueError("gold_usd_per_oz and usd_inr must be positive")
    base = (gold_usd_per_oz / GRAMS_PER_TROY_OUNCE) * 10.0 * usd_inr
    return float(base * (1 + import_duty_pct / 100.0) * (1 + gst_pct / 100.0))


def is_us_market_open(now_utc: datetime | None = None) -> bool:
    """Approximate regular US equity market hours (Mon-Fri 09:30-16:00 America/New_York)."""
    from zoneinfo import ZoneInfo

    now_et = (now_utc or datetime.now(timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    if now_et.weekday() >= 5:
        return False
    minutes = now_et.hour * 60 + now_et.minute
    return (9 * 60 + 30) <= minutes < (16 * 60)


def fetch_live_quotes() -> dict:
    """Fetch the latest available market quotes (intraday if open, else latest close)."""
    import yfinance as yf

    extra = {"GOLD_OZ": "GC=F", "USDINR": "USDINR=X", "DXY": "DX-Y.NYB", "TNX": "^TNX"}
    all_tickers = {**TICKERS, **extra}
    quotes = {}
    for label, symbol in all_tickers.items():
        try:
            ticker = yf.Ticker(symbol)
            price = None
            fast = getattr(ticker, "fast_info", None)
            if fast is not None:
                price = fast.get("lastPrice") or fast.get("regularMarketPrice") or fast.get("previousClose")
            if price is None or float(price) <= 0:
                hist = ticker.history(period="5d", interval="1h")
                if hist is not None and not hist.empty:
                    price = float(hist["Close"].dropna().iloc[-1])
            if price is not None and float(price) > 0:
                quotes[label] = float(price)
        except Exception:
            continue

    missing_core = [c for c in COLUMNS if c not in quotes]
    if missing_core:
        raise RuntimeError(f"Could not fetch live quotes for: {', '.join(missing_core)}.")

    now_utc = datetime.now(timezone.utc)
    usd_inr = quotes.get("USDINR")
    gold_oz = quotes.get("GOLD_OZ")
    inr_10g = estimate_inr_per_10g(gold_oz, usd_inr) if (usd_inr and gold_oz) else None

    return {
        "prices": {c: quotes[c] for c in COLUMNS},
        "gold_oz": gold_oz,
        "usd_inr": usd_inr,
        "dxy": quotes.get("DXY"),
        "tnx": quotes.get("TNX"),
        "inr_per_10g": inr_10g,
        "market_open": is_us_market_open(now_utc),
        "fetched_at": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
    }
