"""TradingView signals fetcher — pulls live technical analysis recommendations
for gold (OANDA:XAUUSD, TVC:GOLD) across all TV timeframes.

Uses TV's public scanner API directly (no auth, no library dependency).
"""
from __future__ import annotations

import time

import requests

SCANNER_URL = "https://scanner.tradingview.com/cfd/scan"
SYMBOLS = ["TVC:GOLD", "OANDA:XAUUSD"]
# Timeframe suffix as TradingView uses them. Empty string = daily.
TIMEFRAMES = [
    ("1m",  "|1"),
    ("5m",  "|5"),
    ("15m", "|15"),
    ("1h",  "|60"),
    ("4h",  "|240"),
    ("1D",  ""),
    ("1W",  "|1W"),
    ("1M",  "|1M"),
]
_CACHE: dict = {"t": 0, "data": None}
_TTL = 60  # 1-min cache (TV updates these every 1 min)


def _label(v: float | None) -> str:
    if v is None:
        return "—"
    if v >= 0.5:
        return "STRONG BUY"
    if v >= 0.1:
        return "BUY"
    if v > -0.1:
        return "NEUTRAL"
    if v > -0.5:
        return "SELL"
    return "STRONG SELL"


def _score_pct(v: float | None) -> int | None:
    """Map TV recommend [-1..+1] to our [-100..+100] scale."""
    if v is None:
        return None
    return round(v * 100)


def fetch_tradingview() -> dict:
    now = time.time()
    if _CACHE["data"] and now - _CACHE["t"] < _TTL:
        return _CACHE["data"]

    # Build columns: Recommend.All, Recommend.MA, Recommend.Other for each timeframe
    columns = ["close"]
    for _, suffix in TIMEFRAMES:
        columns += [f"Recommend.All{suffix}", f"Recommend.MA{suffix}", f"Recommend.Other{suffix}"]

    try:
        r = requests.post(
            SCANNER_URL,
            json={"symbols": {"tickers": SYMBOLS}, "columns": columns},
            headers={"User-Agent": "Mozilla/5.0", "Origin": "https://www.tradingview.com"},
            timeout=12,
        )
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        return {"error": str(e)}

    out_symbols = []
    for row in data.get("data", []):
        sym = row["s"]
        vals = row["d"]
        close_px = vals[0]
        per_tf = []
        idx = 1
        for label, _ in TIMEFRAMES:
            overall = vals[idx]
            ma = vals[idx + 1]
            oscillators = vals[idx + 2]
            idx += 3
            per_tf.append({
                "timeframe": label,
                "overall_score": _score_pct(overall),
                "overall_label": _label(overall),
                "ma_score": _score_pct(ma),
                "ma_label": _label(ma),
                "oscillators_score": _score_pct(oscillators),
                "oscillators_label": _label(oscillators),
            })
        out_symbols.append({"symbol": sym, "close": close_px, "by_timeframe": per_tf})

    out = {
        "symbols": out_symbols,
        "fetched_at": time.time(),
        "note": "TV timeframes refer to CANDLE intervals used for analysis (1m = 1-minute candles, 1M = monthly candles). They are NOT forecast horizons.",
    }
    _CACHE["t"] = now
    _CACHE["data"] = out
    return out
