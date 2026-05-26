"""Geopolitics + macro news sentiment agent.

Free-stack design (no API keys):
  News:  GDELT Doc API (free, no key)
  Score: FinBERT (ProsusAI/finbert) loaded locally via transformers

Key insight: FinBERT's positive/negative polarity is about *market sentiment*,
which does NOT map cleanly to gold direction. A "positive" economy story is
typically *bearish* for gold (risk-on, rates stay high). So we use:
  1. Theme classification via keyword matching → known gold direction per theme
  2. FinBERT confidence as the intensity multiplier
  3. Fallback to weak inverse-of-FinBERT when no theme matches

First run downloads the FinBERT model (~440MB) into the HF cache.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import requests

from .base import Agent, AgentSignal

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
UA = "Mozilla/5.0 (gold-dashboard)"

# Themes → (keywords, sign for gold, weight)
# weights tune relative importance; +1 = strongly bullish, -1 = strongly bearish
THEMES: list[tuple[str, list[str], float]] = [
    ("war_crisis",         ["war", "invasion", "missile", "strike", "attack", "ceasefire collapse",
                            "conflict escalation", "sanctions", "geopolitical tension", "terror"],
                           +0.9),
    ("safe_haven_demand",  ["safe haven", "safe-haven", "flight to safety", "haven demand", "risk-off"],
                           +1.0),
    ("rate_dovish",        ["rate cut", "rate cuts", "dovish", "fed pivot", "easing",
                            "stimulus", "qe", "quantitative easing", "lower for longer"],
                           +0.9),
    ("rate_hawkish",       ["rate hike", "rate hikes", "hawkish", "tightening", "higher for longer",
                            "restrictive policy", "qt"],
                           -0.9),
    ("inflation_up",       ["inflation surge", "sticky inflation", "hot cpi", "cpi rises",
                            "price pressures", "stagflation"],
                           +0.6),
    ("inflation_down",     ["disinflation", "cooling inflation", "cpi cools", "soft cpi"],
                           -0.4),
    ("dollar_strong",      ["strong dollar", "dxy surge", "dollar rally", "greenback rises"],
                           -0.8),
    ("dollar_weak",        ["weak dollar", "dollar drops", "dxy falls", "dollar slumps"],
                           +0.8),
    ("central_bank_buy",   ["central bank buying", "central banks buy", "pboc gold",
                            "reserve diversification", "de-dollarization", "dedollarization"],
                           +0.8),
    ("recession",          ["recession", "hard landing", "economic contraction", "downturn"],
                           +0.6),
    ("risk_on",            ["risk-on", "risk on", "rally", "record high", "soft landing",
                            "all-time high", "bull market"],
                           -0.4),
    ("stock_crash",        ["stock crash", "market plunge", "vix spike", "selloff intensifies",
                            "market panic"],
                           +0.9),
    ("gold_etf_inflow",    ["gold etf inflow", "gld inflow", "etf inflows gold"],
                           +0.7),
    ("gold_etf_outflow",   ["gold etf outflow", "gld outflow", "etf outflows gold"],
                           -0.7),
    ("gold_price_up",      ["gold rallies", "gold surges", "gold price hits", "gold record",
                            "gold all-time high", "gold breaks"],
                           +0.5),
    ("gold_price_down",    ["gold plunges", "gold sinks", "gold tumbles", "gold sells off"],
                           -0.5),
]

_pipeline = None
_news_cache: dict[str, Any] = {"t": 0.0, "data": []}
_NEWS_TTL = 600  # 10 min


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
        # Explicit load avoids meta-tensor issues from accelerate auto device_map.
        tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        model = AutoModelForSequenceClassification.from_pretrained(
            "ProsusAI/finbert",
            torch_dtype=torch.float32,
        )
        model = model.to("cpu")
        model.eval()
        _pipeline = pipeline(
            "sentiment-analysis",
            model=model,
            tokenizer=tokenizer,
            device=-1,
            top_k=None,
        )
    return _pipeline


def _fetch_news(max_per_query: int = 25) -> list[str]:
    now = time.time()
    if _news_cache["data"] and now - _news_cache["t"] < _NEWS_TTL:
        return _news_cache["data"]

    queries = [
        '"gold price" sourcelang:english',
        '(gold OR bullion) (fed OR fomc OR rates OR inflation) sourcelang:english',
        '("gold price" OR "safe haven" OR "central bank gold") sourcelang:english',
    ]
    seen = set()
    headlines: list[str] = []
    for q in queries:
        try:
            r = requests.get(
                GDELT_URL,
                params={
                    "query": q,
                    "mode": "ArtList",
                    "format": "json",
                    "timespan": "24h",
                    "maxrecords": str(max_per_query),
                    "sort": "DateDesc",
                },
                headers={"User-Agent": UA},
                timeout=12,
            )
            data = r.json()
        except Exception:
            continue
        for art in data.get("articles", []):
            t = (art.get("title") or "").strip()
            # Strip the "Section - " prefix GDELT often adds
            if " - " in t and len(t.split(" - ", 1)[0]) < 40:
                t = t.split(" - ", 1)[1]
            tk = t.lower()
            if t and tk not in seen and len(t) > 15:
                seen.add(tk)
                headlines.append(t)

    # Only overwrite cache if we actually got headlines.
    # GDELT can return empty on transient errors — keep last good cache.
    if headlines:
        _news_cache["t"] = now
        _news_cache["data"] = headlines
        return headlines
    # Fallback: return whatever we have (might be empty on first run)
    return _news_cache.get("data", [])


def _classify_themes(headline: str) -> list[tuple[str, float]]:
    """Return list of (theme_name, signed_weight) that this headline matches."""
    hl = headline.lower()
    hits = []
    for name, keywords, weight in THEMES:
        for kw in keywords:
            if kw in hl:
                hits.append((name, weight))
                break  # one match per theme is enough
    return hits


def _score_headline(headline: str, finbert_result: list[dict]) -> tuple[float, list[str]]:
    """Return (gold_score in -1..+1, list of contributing themes)."""
    # finbert_result is list of {"label": "...", "score": ...} for positive/negative/neutral
    scores = {r["label"].lower(): r["score"] for r in finbert_result}
    finbert_intensity = max(scores.get("positive", 0), scores.get("negative", 0)) - scores.get("neutral", 0)
    finbert_intensity = max(0.0, finbert_intensity)  # clamp

    themes = _classify_themes(headline)
    if themes:
        # Each theme contributes weight * intensity. Average across matched themes.
        signed = sum(w for _, w in themes) / len(themes)
        return signed * (0.4 + 0.6 * finbert_intensity), [n for n, _ in themes]

    # No theme matched — use FinBERT polarity as a weak fallback (inverted, since
    # market-positive news is typically gold-bearish)
    pos = scores.get("positive", 0)
    neg = scores.get("negative", 0)
    fallback = (neg - pos) * 0.3  # inverted, dampened
    return fallback, ["fallback"]


class GeopoliticsAgent(Agent):
    name = "geopolitics"
    primary_horizon = "1W"

    def run(self) -> AgentSignal:
        headlines = _fetch_news()
        if not headlines:
            raise ValueError("no news fetched from GDELT")

        # Limit to ~30 for inference speed
        headlines = headlines[:30]

        pipe = _get_pipeline()
        # transformers pipeline returns list-of-list when top_k=None
        raw_results = pipe(headlines, truncation=True, max_length=128, batch_size=8)

        scores = []
        top_drivers: list[tuple[float, str, list[str]]] = []
        theme_counts: dict[str, int] = {}
        for h, fb in zip(headlines, raw_results):
            score, themes = _score_headline(h, fb)
            scores.append(score)
            top_drivers.append((score, h, themes))
            for t in themes:
                theme_counts[t] = theme_counts.get(t, 0) + 1

        # Aggregate: mean of signed scores, scaled to -100..+100
        mean_score = float(np.mean(scores))
        agg_score = float(np.clip(mean_score * 100, -100, 100))

        # Confidence: stronger when many headlines have themes (not just fallback)
        non_fallback = sum(1 for _, _, t in top_drivers if t and t != ["fallback"])
        coverage = non_fallback / len(headlines)
        agreement = abs(mean_score) / (np.std(scores) + 0.1)
        confidence = float(min(0.85, 0.35 + 0.4 * coverage + 0.1 * min(agreement, 2)))

        # Top 3 bullish & bearish drivers
        sorted_drv = sorted(top_drivers, key=lambda x: x[0])
        bears = [(s, h) for s, h, _ in sorted_drv[:3] if s < 0]
        bulls = [(s, h) for s, h, _ in sorted_drv[-3:][::-1] if s > 0]

        top_themes = sorted(theme_counts.items(), key=lambda kv: -kv[1])[:5]
        themes_str = ", ".join(f"{n}×{c}" for n, c in top_themes if n != "fallback") or "no theme matches"

        rationale = (
            f"{len(headlines)} headlines (24h, GDELT). FinBERT+theme score = {agg_score:+.0f}. "
            f"Top themes: {themes_str}. "
            f"Coverage {coverage*100:.0f}% themed."
        )

        return AgentSignal(
            agent=self.name,
            score=agg_score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "n_headlines": len(headlines),
                "mean_signed_score": round(mean_score, 3),
                "themed_coverage_pct": round(coverage * 100, 1),
                "top_themes": dict(top_themes),
                "top_bullish": [{"score": round(s, 2), "headline": h} for s, h in bulls],
                "top_bearish": [{"score": round(s, 2), "headline": h} for s, h in bears],
            },
        )
