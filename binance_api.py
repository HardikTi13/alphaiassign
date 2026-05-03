"""
Binance public API client for fetching BTCUSDT kline (candlestick) data.
Uses data-api.binance.vision — no API key required, no geo-block.
"""

import time
import requests
import pandas as pd
import numpy as np

BASE_URL = "https://data-api.binance.vision/api/v3/klines"


def fetch_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    limit: int = 500,
    start_time: int | None = None,
    end_time: int | None = None,
) -> pd.DataFrame:
    """
    Fetch kline/candlestick data from Binance public API.

    Parameters
    ----------
    symbol : str
        Trading pair (default: BTCUSDT).
    interval : str
        Candle interval (default: 1h).
    limit : int
        Number of candles to fetch (max 1000 per request).
    start_time : int, optional
        Start time in milliseconds.
    end_time : int, optional
        End time in milliseconds.

    Returns
    -------
    pd.DataFrame
        Columns: open_time, open, high, low, close, volume, close_time
    """
    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": min(limit, 1000),
    }
    if start_time is not None:
        params["startTime"] = start_time
    if end_time is not None:
        params["endTime"] = end_time

    resp = requests.get(BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(
        data,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore",
        ],
    )

    # Convert types
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)

    # Keep only useful columns
    df = df[["open_time", "open", "high", "low", "close", "volume", "close_time"]]

    return df


def fetch_klines_multi(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    total_bars: int = 900,
) -> pd.DataFrame:
    """
    Fetch more than 1000 bars by paginating backwards from now.

    Parameters
    ----------
    symbol : str
        Trading pair.
    interval : str
        Candle interval.
    total_bars : int
        Total number of bars to fetch.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame sorted by open_time ascending.
    """
    all_frames = []
    end_time = None  # Start from current time

    remaining = total_bars
    while remaining > 0:
        batch_size = min(remaining, 1000)
        df = fetch_klines(
            symbol=symbol,
            interval=interval,
            limit=batch_size,
            end_time=end_time,
        )
        if df.empty:
            break

        all_frames.append(df)
        remaining -= len(df)

        if remaining > 0:
            # Move end_time to just before the earliest bar in this batch
            earliest_ms = int(df["open_time"].iloc[0].timestamp() * 1000) - 1
            end_time = earliest_ms
            time.sleep(0.1)  # Rate-limit courtesy

    if not all_frames:
        return pd.DataFrame()

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.drop_duplicates(subset="open_time").sort_values("open_time").reset_index(drop=True)

    return combined


if __name__ == "__main__":
    # Quick test
    df = fetch_klines(limit=5)
    print(f"Fetched {len(df)} bars")
    print(df.tail())
    print(f"\nLatest close: ${df['close'].iloc[-1]:,.2f}")
