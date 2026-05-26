"""Catalyst calendar — upcoming events that move gold.

Static for now (FOMC, CPI, NFP, PCE dates published in advance).
Replace with an events API later (e.g. ForexFactory scrape, TradingEconomics paid).
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

# Known schedule of US events for the next 60 days (manually curated).
# Times approximate (release time matters for intraday).
EVENTS: list[dict[str, Any]] = [
    {"date": "2026-05-30", "time_et": "08:30", "event": "Core PCE (Apr)", "impact": "HIGH", "for_gold": "Higher than expected → bearish (rates up). Lower → bullish."},
    {"date": "2026-06-06", "time_et": "08:30", "event": "Non-Farm Payrolls (May)", "impact": "HIGH", "for_gold": "Strong NFP → bearish (Fed stays hawkish). Weak → bullish."},
    {"date": "2026-06-11", "time_et": "08:30", "event": "CPI (May)", "impact": "HIGH", "for_gold": "Sticky inflation → mixed (rates ↑ vs inflation hedge). Cool → bullish."},
    {"date": "2026-06-17", "time_et": "14:00", "event": "FOMC Decision + Dot Plot", "impact": "VERY HIGH", "for_gold": "Dovish dots → strong bullish. Hawkish → bearish."},
    {"date": "2026-06-27", "time_et": "08:30", "event": "Core PCE (May)", "impact": "HIGH", "for_gold": "Fed's preferred gauge — direction critical."},
    {"date": "2026-07-03", "time_et": "08:30", "event": "Non-Farm Payrolls (Jun)", "impact": "HIGH", "for_gold": "Labour market read."},
    {"date": "2026-07-11", "time_et": "08:30", "event": "CPI (Jun)", "impact": "HIGH", "for_gold": "Inflation read pre-FOMC."},
    {"date": "2026-07-29", "time_et": "14:00", "event": "FOMC Decision", "impact": "VERY HIGH", "for_gold": "Rate path inflection."},
]


def upcoming_events(today: date | None = None, limit: int = 8) -> list[dict]:
    today = today or date.today()
    out = []
    for e in EVENTS:
        ed = datetime.strptime(e["date"], "%Y-%m-%d").date()
        if ed >= today:
            days_out = (ed - today).days
            out.append({**e, "days_out": days_out})
        if len(out) >= limit:
            break
    return out
