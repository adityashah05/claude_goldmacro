"""Intraday technical agent — runs on 1h bars instead of daily.

Same logic as TechnicalAgent but tuned for intraday horizons. Drives the
1W meter most heavily and gives an active trader something to fire on.
"""
from __future__ import annotations

import numpy as np

from .base import Agent, AgentSignal
from .data import get_history
from .technical import _rsi, _macd, _atr


class IntradayAgent(Agent):
    name = "intraday"
    primary_horizon = "1W"

    def __init__(self, ticker: str = "GC=F"):
        self.ticker = ticker

    def run(self) -> AgentSignal:
        df = get_history(self.ticker, period="60d", interval="1h").dropna()
        if len(df) < 100:
            raise ValueError("not enough intraday history")

        close = df["Close"]
        rsi = _rsi(close).iloc[-1]
        _, _, hist = _macd(close)
        macd_hist = hist.iloc[-1]
        macd_hist_prev = hist.iloc[-2]
        last = close.iloc[-1]
        # 20-bar (≈3.3 day on 1h) high/low and 50-bar (~1 week)
        hi20 = df["High"].rolling(20).max().iloc[-2]
        lo20 = df["Low"].rolling(20).min().iloc[-2]
        hi50 = df["High"].rolling(50).max().iloc[-2]
        lo50 = df["Low"].rolling(50).min().iloc[-2]
        atr = _atr(df).iloc[-1]

        if rsi >= 70:
            rsi_score = 40 - (rsi - 70) * 4
        elif rsi <= 30:
            rsi_score = -40 + (30 - rsi) * 4
        else:
            rsi_score = (rsi - 50) * 2

        macd_score = float(np.clip(macd_hist / (close.std() * 0.05 + 1e-9) * 50, -100, 100))
        macd_score += 10 if macd_hist > macd_hist_prev else -10
        macd_score = float(np.clip(macd_score, -100, 100))

        if last > hi50:
            breakout_score = min(100, (last - hi50) / atr * 60)
            breakout_kind = f"breaking 50-bar hi {hi50:.1f}"
        elif last < lo50:
            breakout_score = max(-100, -(lo50 - last) / atr * 60)
            breakout_kind = f"breaking 50-bar lo {lo50:.1f}"
        elif last > hi20:
            breakout_score = 40
            breakout_kind = f"above 20-bar hi {hi20:.1f}"
        elif last < lo20:
            breakout_score = -40
            breakout_kind = f"below 20-bar lo {lo20:.1f}"
        else:
            mid = (hi20 + lo20) / 2
            breakout_score = (last - mid) / ((hi20 - lo20) / 2 + 1e-9) * 25
            breakout_kind = f"range {lo20:.1f}-{hi20:.1f}"

        score = float(np.clip(np.mean([rsi_score, macd_score, breakout_score]), -100, 100))
        signs = [np.sign(x) for x in (rsi_score, macd_score, breakout_score) if x != 0]
        agree = abs(sum(signs)) / max(len(signs), 1)
        confidence = float(0.4 + 0.6 * agree)

        rationale = (
            f"1h: RSI={rsi:.1f} ({rsi_score:+.0f}), MACD-hist={macd_hist:+.2f} ({macd_score:+.0f}), "
            f"{breakout_kind} ({breakout_score:+.0f}). Last {last:.1f}, ATR {atr:.1f}."
        )

        return AgentSignal(
            agent=self.name,
            score=score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "rsi_1h": float(rsi),
                "macd_hist_1h": float(macd_hist),
                "atr_1h": float(atr),
                "hi20_1h": float(hi20),
                "lo20_1h": float(lo20),
                "hi50_1h": float(hi50),
                "lo50_1h": float(lo50),
                "last": float(last),
            },
        )
