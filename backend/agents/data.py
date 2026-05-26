"""Cached data loader for live + backtest usage.

Two modes:
1) LIVE: get_history(ticker, period, interval) — uses yfinance period strings, 60s cache.
2) BACKTEST: a context-managed `as_of_date` lets agents see only data <= that date.
   Internally we download a wide range once per ticker and slice it.
"""
from __future__ import annotations

import contextvars
import time
from datetime import date, datetime, timedelta

import pandas as pd
import yfinance as yf

_CACHE: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}
_BACKTEST_CACHE: dict[str, pd.DataFrame] = {}
_TTL_SECONDS = 60

# Thread-safe context variable for the backtest "as_of_date" cutoff.
_AS_OF: contextvars.ContextVar[date | None] = contextvars.ContextVar("as_of", default=None)


def set_as_of(d: date | None) -> None:
    """Pin the data layer to `d`. Pass None to return to live mode."""
    _AS_OF.set(d)


def get_as_of() -> date | None:
    return _AS_OF.get()


def _period_to_days(period: str) -> int:
    table = {"5d": 7, "1mo": 31, "3mo": 93, "6mo": 186, "1y": 366, "2y": 732, "5y": 1830}
    return table.get(period, 366)


def _load_wide(ticker: str, interval: str = "1d") -> pd.DataFrame:
    """Cache the full historical download once per ticker — used for backtests."""
    key = f"{ticker}|{interval}|wide"
    if key in _BACKTEST_CACHE:
        return _BACKTEST_CACHE[key]
    # Pull as much as yfinance gives us for daily
    df = yf.download(ticker, period="5y", interval=interval, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    # Normalize index to date for cleaner slicing on daily
    if interval == "1d":
        df.index = pd.to_datetime(df.index).normalize()
    _BACKTEST_CACHE[key] = df
    return df


def get_history(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    as_of = get_as_of()
    if as_of is None:
        # LIVE mode — original behavior
        key = (ticker, f"{period}|{interval}")
        now = time.time()
        if key in _CACHE:
            ts, df = _CACHE[key]
            if now - ts < _TTL_SECONDS:
                return df
        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        _CACHE[key] = (now, df)
        return df

    # BACKTEST mode — return slice ending at as_of, of length `period` worth of bars.
    wide = _load_wide(ticker, interval=interval)
    if wide.empty:
        return wide
    cutoff = pd.Timestamp(as_of)
    sliced = wide.loc[:cutoff]
    n_days = _period_to_days(period)
    # Truncate to last N days within slice
    start = cutoff - pd.Timedelta(days=n_days)
    return sliced.loc[start:cutoff].copy()
