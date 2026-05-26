"""CFTC Commitments of Traders — Managed Money positioning in COMEX Gold.

Source: CFTC public Socrata endpoint (no API key required).
Disaggregated futures-only report, contract code 088691.
Updated weekly (Tuesday data, published Friday).
"""
from __future__ import annotations

import time

import numpy as np
import requests

from .base import Agent, AgentSignal
from .data import get_as_of

CFTC_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"

_CACHE: dict[str, tuple[float, list[dict]]] = {}
_TTL = 3600  # 1 hour — data only updates weekly


def _fetch(weeks: int = 156) -> list[dict]:
    key = f"gold-{weeks}"
    now = time.time()
    if key in _CACHE and now - _CACHE[key][0] < _TTL:
        return _CACHE[key][1]
    params = {
        "$where": "commodity_name='GOLD'",
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": str(weeks),
    }
    r = requests.get(CFTC_URL, params=params, timeout=15)
    r.raise_for_status()
    data = r.json()
    _CACHE[key] = (now, data)
    return data


class CFTCAgent(Agent):
    """Managed money net long / open interest, plus 3-year percentile.

    Extremes (>90 pctile) → contrarian sell. Rising from neutral → bullish trend.
    """

    name = "cftc"
    primary_horizon = "1M"

    def run(self) -> AgentSignal:
        rows = _fetch(weeks=300)  # ~5+ years for backtest coverage
        if len(rows) < 30:
            raise ValueError("not enough COT history")

        # Honor as_of cutoff if backtesting
        as_of = get_as_of()
        if as_of is not None:
            cutoff = as_of.isoformat()
            rows = [r for r in rows if r["report_date_as_yyyy_mm_dd"][:10] <= cutoff]
            if len(rows) < 30:
                raise ValueError("not enough COT history at as_of cutoff")

        # Sort ascending by date for time series math
        rows = sorted(rows, key=lambda r: r["report_date_as_yyyy_mm_dd"])

        net_long = []          # Managed Money (specs)
        net_pct_oi = []
        net_long_comm = []     # Producer/Merchant (commercials) — the "smart money" hedgers
        for r in rows:
            ml = int(r["m_money_positions_long_all"])
            ms = int(r["m_money_positions_short_all"])
            cl = int(r["prod_merc_positions_long"])
            cs = int(r["prod_merc_positions_short"])
            oi = max(int(r["open_interest_all"]), 1)
            net = ml - ms
            net_long.append(net)
            net_pct_oi.append(net / oi * 100)
            net_long_comm.append(cl - cs)

        latest_net = net_long[-1]
        latest_pct = net_pct_oi[-1]
        # Percentile of latest net within full history (0-100)
        arr = np.array(net_long)
        pctile = float((arr <= latest_net).sum() / len(arr) * 100)

        # Week-over-week change
        wow_change = net_long[-1] - net_long[-2]
        # 4-week change
        m1_change = net_long[-1] - net_long[-5] if len(net_long) >= 5 else 0

        # Scoring
        # 1) Extremes are contrarian: pctile > 90 → bearish, < 10 → bullish
        if pctile > 90:
            extreme_score = -((pctile - 90) / 10) * 60  # max -60
        elif pctile < 10:
            extreme_score = ((10 - pctile) / 10) * 60
        else:
            # Mid-zone: positioning aligned with trend → mild trend follow
            extreme_score = (pctile - 50) / 50 * 25

        # 2) Recent flow direction: increasing net longs = bullish flow
        flow_score = float(np.clip(m1_change / 20000 * 50, -50, 50))

        # Commercial hedgers (Producer/Merchant) — when they go MORE NET LONG (less short
        # than usual), they expect prices to RISE → bullish gold. They're usually structurally
        # short for hedging, so a reduction in net short = bullish signal.
        comm_latest = net_long_comm[-1]
        comm_arr = np.array(net_long_comm)
        comm_pctile = float((comm_arr <= comm_latest).sum() / len(comm_arr) * 100)
        # Commercials at high net long pctile (i.e. less hedged than usual) = bullish gold
        commercial_score = float(np.clip((comm_pctile - 50) / 50 * 30, -30, 30))

        # MM vs Commercial divergence: when specs are extreme one way and commercials
        # are the opposite, commercials usually win.
        divergence_bonus = 0.0
        if (pctile > 80 and comm_pctile > 70):
            # Specs heavily long but commercials also long (rare) → strong confirmation
            divergence_bonus = 10
        elif (pctile > 80 and comm_pctile < 30):
            # Specs piled in, commercials hedging hard → bearish divergence
            divergence_bonus = -20
        elif (pctile < 20 and comm_pctile > 70):
            # Specs capitulated, commercials accumulating → bullish divergence
            divergence_bonus = +25

        score = float(np.clip(extreme_score + flow_score + commercial_score + divergence_bonus, -100, 100))

        # Confidence: more signals agreeing = higher conviction
        sub_signs = [np.sign(extreme_score), np.sign(flow_score), np.sign(commercial_score), np.sign(divergence_bonus)]
        nonzero = [s for s in sub_signs if s != 0]
        agree_frac = abs(sum(nonzero)) / max(len(nonzero), 1) if nonzero else 0
        confidence = float(min(0.92, 0.45 + 0.45 * agree_frac))

        latest_date = rows[-1]["report_date_as_yyyy_mm_dd"][:10]
        div_note = ""
        if abs(divergence_bonus) > 0:
            div_note = " [SMART-MONEY divergence]" if divergence_bonus != 0 else ""
        rationale = (
            f"MM net {latest_net:,} ({latest_pct:.1f}%OI, {pctile:.0f}th pctile). "
            f"WoW {wow_change:+,}, 4w {m1_change:+,}. "
            f"Commercials net {comm_latest:+,} ({comm_pctile:.0f}th pctile → {commercial_score:+.0f}). "
            f"Extreme {extreme_score:+.0f}, flow {flow_score:+.0f}, divergence {divergence_bonus:+.0f}{div_note}. "
            f"As of {latest_date}."
        )

        return AgentSignal(
            agent=self.name,
            score=score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "mm_net_long": int(latest_net),
                "mm_net_pct_oi": round(latest_pct, 2),
                "mm_pctile_3y": round(pctile, 1),
                "wow_change": int(wow_change),
                "m1_change": int(m1_change),
                "commercial_net": int(comm_latest),
                "commercial_pctile_3y": round(comm_pctile, 1),
                "divergence_bonus": float(divergence_bonus),
                "report_date": latest_date,
            },
        )
