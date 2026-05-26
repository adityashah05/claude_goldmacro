"""Bond yield agent — yield curve shape and TIPS-proxy real yield direction.

Free proxies via yfinance:
  ^IRX = 13-week Tbill (3m)
  ^FVX = 5y
  ^TNX = 10y
  ^TYX = 30y

Real-yield proxy: 10y nominal - 5y nominal slope as a stand-in (TIPS not on yfinance).
A flattening / inverting curve + falling nominals = bullish gold (recession fear).
A steepening curve with rising long end = bearish gold (growth/inflation premium).
"""
from __future__ import annotations

import numpy as np

from .base import Agent, AgentSignal
from .data import get_history


class BondYieldAgent(Agent):
    name = "bond_yield"
    primary_horizon = "1M"

    def run(self) -> AgentSignal:
        y3m = get_history("^IRX", period="6mo", interval="1d")["Close"].dropna()
        y5 = get_history("^FVX", period="6mo", interval="1d")["Close"].dropna()
        y10 = get_history("^TNX", period="6mo", interval="1d")["Close"].dropna()
        y30 = get_history("^TYX", period="6mo", interval="1d")["Close"].dropna()

        if min(len(y3m), len(y5), len(y10), len(y30)) < 30:
            raise ValueError("not enough yield history")

        last_3m, last_5, last_10, last_30 = float(y3m.iloc[-1]), float(y5.iloc[-1]), float(y10.iloc[-1]), float(y30.iloc[-1])
        spread_10_3m = last_10 - last_3m  # 10y - 3m, inverted < 0
        spread_30_5 = last_30 - last_5    # long-end steepness

        # 20-day changes
        chg_10 = last_10 - float(y10.iloc[-20])
        chg_30 = last_30 - float(y30.iloc[-20])
        chg_spread_20 = spread_10_3m - (float(y10.iloc[-20]) - float(y3m.iloc[-20]))

        # Scoring
        # Inverted/flattening curve while nominals fall → bullish gold
        invert_score = 0.0
        if spread_10_3m < 0:
            invert_score = 40  # actively inverted = recession bid
        elif spread_10_3m < 0.5:
            invert_score = 20

        # Falling 10y is bullish for gold
        nominal_score = float(np.clip(-chg_10 / 0.30 * 40, -60, 60))

        # Falling long end while short stable = bull steepening fail OR flattening = ambiguous
        # Rising long end (term premium) is bearish gold
        long_end_score = float(np.clip(-chg_30 / 0.30 * 20, -30, 30))

        score = float(np.clip(invert_score + nominal_score + long_end_score, -100, 100))
        confidence = 0.55 if abs(score) > 30 else 0.4

        curve_state = (
            "INVERTED" if spread_10_3m < 0
            else "FLAT" if spread_10_3m < 0.5
            else "NORMAL" if spread_10_3m < 2
            else "STEEP"
        )

        rationale = (
            f"Curve {curve_state}: 3m {last_3m:.2f}% / 5y {last_5:.2f}% / 10y {last_10:.2f}% / 30y {last_30:.2f}%. "
            f"10y-3m spread {spread_10_3m:+.2f}pp ({chg_spread_20:+.2f}pp 20d). "
            f"20d Δ: 10y {chg_10:+.2f}pp, 30y {chg_30:+.2f}pp. "
            f"Invert {invert_score:+.0f}, nominal {nominal_score:+.0f}, long-end {long_end_score:+.0f}."
        )

        return AgentSignal(
            agent=self.name,
            score=score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "y3m_pct": last_3m,
                "y5_pct": last_5,
                "y10_pct": last_10,
                "y30_pct": last_30,
                "spread_10y_3m_pp": round(spread_10_3m, 3),
                "spread_30y_5y_pp": round(spread_30_5, 3),
                "curve_state": curve_state,
                "chg_10y_20d_pp": round(chg_10, 3),
                "chg_30y_20d_pp": round(chg_30, 3),
            },
        )
