from __future__ import annotations

import numpy as np

from .base import Agent, AgentSignal
from .data import get_history


class RatesAgent(Agent):
    """Gold is inversely correlated with real yields and DXY.

    Uses ^TNX (10Y nominal yield, x10) and DX-Y.NYB (DXY) as free proxies.
    Bullish for gold when yields/DXY are falling.
    """

    name = "rates"
    primary_horizon = "1M"

    def run(self) -> AgentSignal:
        tnx = get_history("^TNX", period="6mo", interval="1d").dropna()
        dxy = get_history("DX-Y.NYB", period="6mo", interval="1d").dropna()
        tip = get_history("TIP", period="6mo", interval="1d").dropna()  # iShares TIPS ETF
        if len(tnx) < 30 or len(dxy) < 30 or len(tip) < 30:
            raise ValueError("not enough rates/dxy/tip history")

        # yfinance now returns ^TNX directly as yield in % (e.g. 4.55 = 4.55%)
        y_last = float(tnx["Close"].iloc[-1])
        y_20 = float(tnx["Close"].iloc[-20])
        y_chg = y_last - y_20  # in percentage points

        dxy_last = dxy["Close"].iloc[-1]
        dxy_20 = dxy["Close"].iloc[-20]
        dxy_chg_pct = (dxy_last / dxy_20 - 1) * 100

        # Real yield proxy: TIP ETF (iShares TIPS Bond) is inversely linked to real yields.
        # If TIP price falls → real yields rising → bearish gold.
        tip_last = float(tip["Close"].iloc[-1])
        tip_20 = float(tip["Close"].iloc[-20])
        tip_chg_pct = (tip_last / tip_20 - 1) * 100
        # Rising TIP (falling real yields) is bullish gold. ~1.5% move over 20d is meaningful.
        real_yield_score = float(np.clip(tip_chg_pct / 1.5 * 50, -100, 100))

        # Falling yields → bullish gold. ~0.25pp move over 20d is meaningful.
        yield_score = float(np.clip(-y_chg / 0.25 * 50, -100, 100))
        # Falling DXY → bullish gold. ~2% move over 20d is meaningful.
        dxy_score = float(np.clip(-dxy_chg_pct / 2.0 * 50, -100, 100))

        # Real yield is the strongest single driver — weight it most.
        score = float(np.clip(0.45 * real_yield_score + 0.30 * yield_score + 0.25 * dxy_score, -100, 100))

        # Confidence: count how many of (real_yield, nominal, dxy) agree on direction
        signs = [np.sign(real_yield_score), np.sign(yield_score), np.sign(dxy_score)]
        nonzero = [s for s in signs if s != 0]
        agree = abs(sum(nonzero)) / max(len(nonzero), 1)
        confidence = float(min(0.92, 0.40 + 0.50 * agree))

        n_aligned = abs(sum(nonzero))
        align_label = "fully aligned" if n_aligned == 3 else "2 of 3 aligned" if n_aligned == 2 else "mixed"

        rationale = (
            f"10Y {y_last:.2f}% ({y_chg:+.2f}pp 20d → {yield_score:+.0f}), "
            f"DXY {dxy_last:.2f} ({dxy_chg_pct:+.2f}% → {dxy_score:+.0f}), "
            f"TIP (real-yield proxy) {tip_chg_pct:+.2f}% → {real_yield_score:+.0f}. {align_label} for gold."
        )

        return AgentSignal(
            agent=self.name,
            score=score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "us10y_pct": float(y_last),
                "us10y_chg_pp_20d": float(y_chg),
                "dxy": float(dxy_last),
                "dxy_chg_pct_20d": float(dxy_chg_pct),
                "tip_etf": tip_last,
                "tip_chg_pct_20d": round(tip_chg_pct, 2),
                "real_yield_score": round(real_yield_score, 1),
                "alignment": align_label,
            },
        )
