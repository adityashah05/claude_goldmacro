from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Agent, AgentSignal
from .data import get_history


class MovingAvgAgent(Agent):
    """Trend agent: 20/50/200 DMA stack, slope, golden/death cross."""

    name = "moving_avg"
    primary_horizon = "1M"

    def __init__(self, ticker: str = "GC=F"):
        self.ticker = ticker

    def run(self) -> AgentSignal:
        df = get_history(self.ticker, period="2y", interval="1d").dropna()
        if len(df) < 220:
            raise ValueError("not enough history for 200DMA")
        close = df["Close"]
        ma20 = close.rolling(20).mean()
        ma50 = close.rolling(50).mean()
        ma200 = close.rolling(200).mean()
        last = close.iloc[-1]
        m20, m50, m200 = ma20.iloc[-1], ma50.iloc[-1], ma200.iloc[-1]

        # Stack score: ideal bullish = price > 20 > 50 > 200
        stack = 0
        if last > m20: stack += 1
        if m20 > m50: stack += 1
        if m50 > m200: stack += 1
        if last < m20: stack -= 1
        if m20 < m50: stack -= 1
        if m50 < m200: stack -= 1
        stack_score = stack / 3 * 60  # max ±60

        # Slope of 50DMA (last 10 days) normalized by price
        slope50 = (ma50.iloc[-1] - ma50.iloc[-10]) / m50
        slope_score = float(np.clip(slope50 * 5000, -40, 40))

        # MA ribbon (8/13/21/34/55) — Fibonacci-spaced shorter MAs
        ribbon_periods = [8, 13, 21, 34, 55]
        ribbon_vals = [close.rolling(p).mean().iloc[-1] for p in ribbon_periods]
        # Aligned bullish: each MA above the next longer one
        bull_aligned = all(ribbon_vals[i] > ribbon_vals[i+1] for i in range(len(ribbon_vals)-1))
        bear_aligned = all(ribbon_vals[i] < ribbon_vals[i+1] for i in range(len(ribbon_vals)-1))
        ribbon_score = 25 if bull_aligned else (-25 if bear_aligned else 0)

        # Distance from 200DMA in ATR units (how stretched)
        atr_series = pd.concat([
            (df["High"] - df["Low"]),
            (df["High"] - close.shift()).abs(),
            (df["Low"] - close.shift()).abs(),
        ], axis=1).max(axis=1).rolling(14).mean()
        atr = atr_series.iloc[-1]
        atr_from_200 = (last - m200) / atr  # positive = above
        stretch_warn = abs(atr_from_200) > 5  # potential mean-reversion zone

        # Golden/death cross detection in last 20 sessions
        cross_score = 0.0
        recent = ma50 - ma200
        if recent.iloc[-20] < 0 and recent.iloc[-1] > 0:
            cross_score = 30  # fresh golden cross
        elif recent.iloc[-20] > 0 and recent.iloc[-1] < 0:
            cross_score = -30  # fresh death cross

        score = float(np.clip(stack_score + slope_score + cross_score + ribbon_score, -100, 100))

        # Confidence: stack alignment + ribbon alignment both confirm
        confidence = 0.45 + 0.30 * (abs(stack) / 3)
        if bull_aligned or bear_aligned:
            confidence += 0.15
        if stretch_warn:
            confidence -= 0.10  # mean-reversion risk dampens trend confidence
        confidence = float(np.clip(confidence, 0.2, 0.95))

        pct_vs_200 = (last / m200 - 1) * 100
        ribbon_state = "BULL aligned" if bull_aligned else "BEAR aligned" if bear_aligned else "tangled"
        rationale = (
            f"price {last:.1f} vs 20/50/200DMA {m20:.1f}/{m50:.1f}/{m200:.1f} (stack {stack_score:+.0f}), "
            f"50DMA slope {slope50*100:+.2f}% ({slope_score:+.0f}), cross {cross_score:+.0f}. "
            f"Ribbon (8/13/21/34/55) {ribbon_state} ({ribbon_score:+.0f}). "
            f"Price {pct_vs_200:+.1f}% vs 200DMA ({atr_from_200:+.1f} ATR){' [STRETCHED]' if stretch_warn else ''}."
        )

        return AgentSignal(
            agent=self.name,
            score=score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "last": float(last),
                "ma20": float(m20),
                "ma50": float(m50),
                "ma200": float(m200),
                "pct_vs_200": float(pct_vs_200),
                "slope50_pct": float(slope50 * 100),
                "ribbon_state": ribbon_state,
                "ribbon_vals": [round(float(v), 2) for v in ribbon_vals],
                "atr_dist_from_200": float(atr_from_200),
                "stretch_warning": bool(stretch_warn),
            },
        )
