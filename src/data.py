"""
Data fetching.

Pulls historical daily prices for a universe of tickers via yfinance,
aligns them into a single price DataFrame, and caches to disk so you're
not re-downloading on every run.

Requires internet access — this will NOT run in a sandboxed environment
with no outbound network, only on your own machine.
"""
import os
import pandas as pd
import yfinance as yf

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "cache")


def fetch_prices(tickers, start="2016-01-01", end=None, use_cache=True):
    """
    Fetch adjusted close prices for a list of tickers, aligned on a
    common date index. Returns a DataFrame: rows = dates, columns = tickers.

    Rows with ANY missing ticker are dropped (simplest correct choice for
    a pairs-trading universe — every pair needs both legs present).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = "-".join(sorted(tickers))
    cache_path = os.path.join(CACHE_DIR, f"prices_{key}_{start}_{end}.csv")

    if use_cache and os.path.exists(cache_path):
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

    # yfinance's column shape has shifted across versions. Handle both:
    # MultiIndex (ticker, field) or (field, ticker), and the single-ticker
    # flat case. If this errors on your machine, print(raw.columns) first.
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"]
        else:
            prices = raw.xs("Close", axis=1, level=1)
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.dropna(how="all", axis=0)
    prices = prices.dropna(how="any", axis=0)  # every pair needs both legs

    if use_cache:
        prices.to_csv(cache_path)

    return prices


# A reasonable, sector-diversified starter universe. Deliberately NOT
# hand-picked "known" pairs (KO/PEP, GLD/SLV, etc.) — the point of
# screen_pairs() in cointegration.py is to DISCOVER candidates statistically
# rather than trade on folklore. Swap this out as you like.
STARTER_UNIVERSE = [
    "XLE", "XLF", "XLK", "XLU", "XLP", "XLV", "XLI", "XLB", "XLY", "XLC",
    "JPM", "BAC", "GS", "MS",
    "XOM", "CVX",
    "KO", "PEP",
    "V", "MA",
]
