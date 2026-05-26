"""Physical demand agent — ETF & investment demand proxy.

Free signal: SPDR Gold Shares (GLD) is the largest gold ETF. Its tonnage holdings
are the cleanest free proxy for investor demand. yfinance gives us GLD price/volume
which we use as a proxy for net flows (price-volume divergence approach).

Note: WGC central-bank buying data is quarterly and not on a free API. We flag
this as 'context only' in the rationale until a paid feed or scraper is added.
"""
from __future__ import annotations

import numpy as np

from .base import Agent, AgentSignal
from .data import get_history


class PhysicalDemandAgent(Agent):
    name = "physical_demand"
    primary_horizon = "1M"

    def run(self) -> AgentSignal:
        gld = get_history("GLD", period="6mo", interval="1d").dropna()
        iau = get_history("IAU", period="6mo", interval="1d").dropna()  # confirms with second-largest

        if len(gld) < 40 or len(iau) < 40:
            raise ValueError("not enough ETF history")

        # Volume-spike-on-up vs down days as flow proxy
        gld_ret = gld["Close"].pct_change()
        gld_vol = gld["Volume"]
        avg_vol_20 = gld_vol.rolling(20).mean()
        vol_z = (gld_vol - avg_vol_20) / gld_vol.rolling(20).std()

        last_5_rets = gld_ret.iloc[-5:]
        last_5_vol_z = vol_z.iloc[-5:]

        # Net flow proxy: sum of (return × vol_zscore) over 5 days
        flow_proxy = float((last_5_rets * last_5_vol_z).sum())

        # GLD trend
        gld_20d = gld["Close"].iloc[-1] / gld["Close"].iloc[-20] - 1
        iau_20d = iau["Close"].iloc[-1] / iau["Close"].iloc[-20] - 1

        # Premium/discount vs NAV would be best — proxy with GLD vs IAU performance gap
        # Big divergence = flow imbalance into one product
        perf_gap_pct = (gld_20d - iau_20d) * 100

        # Scoring
        # Strong up-day volume bias = accumulation = bullish
        flow_score = float(np.clip(flow_proxy * 40, -60, 60))
        trend_score = float(np.clip(gld_20d * 100 * 8, -40, 40))

        score = float(np.clip(flow_score + trend_score, -100, 100))
        confidence = 0.5

        rationale = (
            f"GLD 20d {gld_20d*100:+.2f}% / IAU 20d {iau_20d*100:+.2f}% (gap {perf_gap_pct:+.2f}pp). "
            f"5d flow proxy (ret×volZ) = {flow_proxy:+.2f} → {flow_score:+.0f}. "
            f"Trend {trend_score:+.0f}. (Note: WGC central-bank flows are quarterly, not in this read.)"
        )

        return AgentSignal(
            agent=self.name,
            score=score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "gld_close": float(gld["Close"].iloc[-1]),
                "gld_20d_pct": round(float(gld_20d * 100), 2),
                "iau_20d_pct": round(float(iau_20d * 100), 2),
                "perf_gap_pp": round(perf_gap_pct, 2),
                "flow_proxy_5d": round(flow_proxy, 3),
            },
        )
