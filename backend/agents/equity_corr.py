"""Equity correlation agent — gold's relationship to risk assets.

Hidden insight: when gold rallies WITH equities, the bull case is fragile
(debasement/momentum chase); when gold rallies AGAINST falling equities, it's
the true safe-haven bid and tends to extend.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Agent, AgentSignal
from .data import get_history


class EquityCorrAgent(Agent):
    name = "equity_corr"
    primary_horizon = "1W"

    def run(self) -> AgentSignal:
        gold = get_history("GC=F", period="6mo", interval="1d")["Close"].dropna()
        spx = get_history("^GSPC", period="6mo", interval="1d")["Close"].dropna()
        vix = get_history("^VIX", period="6mo", interval="1d")["Close"].dropna()

        df = pd.concat([gold, spx, vix], axis=1, keys=["g", "s", "v"]).dropna()
        if len(df) < 40:
            raise ValueError("not enough data")

        rets = df[["g", "s"]].pct_change().dropna()
        corr30 = rets["g"].rolling(30).corr(rets["s"]).iloc[-1]
        corr10 = rets["g"].rolling(10).corr(rets["s"]).iloc[-1]
        corr_delta = corr10 - corr30  # corr is moving in this direction

        # Recent moves
        g_5d = df["g"].iloc[-1] / df["g"].iloc[-5] - 1
        s_5d = df["s"].iloc[-1] / df["s"].iloc[-5] - 1
        vix_last = df["v"].iloc[-1]
        vix_5d_chg = df["v"].iloc[-1] - df["v"].iloc[-5]

        # Scoring
        # If gold is up and equities are down with rising VIX → strong safe-haven bid (bullish)
        # If correlation is breaking down (delta negative) while gold rises → decorrelation = bullish
        safe_haven_score = 0.0
        if g_5d > 0.005 and s_5d < -0.005 and vix_5d_chg > 1:
            safe_haven_score = 60
        elif g_5d > 0 and corr_delta < -0.2:
            safe_haven_score = 30  # decorrelating from risk

        # Risk-on score: gold up with equities up = momentum/debasement, weaker signal
        risk_on_score = 0.0
        if g_5d > 0.005 and s_5d > 0.005 and corr30 > 0.3:
            risk_on_score = 15  # mild bullish, but fragile

        # Bearish: gold down with falling VIX & rising stocks = no fear bid
        risk_off_score = 0.0
        if g_5d < -0.005 and s_5d > 0 and vix_5d_chg < 0:
            risk_off_score = -45

        score = float(np.clip(safe_haven_score + risk_on_score + risk_off_score, -100, 100))
        confidence = 0.5 if score != 0 else 0.3

        rationale = (
            f"30d corr={corr30:+.2f}, 10d corr={corr10:+.2f} (Δ {corr_delta:+.2f}). "
            f"5d: gold {g_5d*100:+.2f}%, SPX {s_5d*100:+.2f}%, VIX {vix_last:.1f} ({vix_5d_chg:+.1f}). "
            f"{'Safe-haven bid' if safe_haven_score>0 else 'Momentum chase' if risk_on_score>0 else 'No fear bid' if risk_off_score<0 else 'No clean regime'}."
        )

        return AgentSignal(
            agent=self.name,
            score=score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "corr_30d": round(float(corr30), 3),
                "corr_10d": round(float(corr10), 3),
                "corr_delta": round(float(corr_delta), 3),
                "gold_5d_pct": round(float(g_5d * 100), 2),
                "spx_5d_pct": round(float(s_5d * 100), 2),
                "vix": round(float(vix_last), 2),
                "vix_5d_change": round(float(vix_5d_chg), 2),
            },
        )
