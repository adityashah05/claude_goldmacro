"""Monte Carlo price forecast for gold.

Method: geometric Brownian motion (GBM) simulation.
- Volatility: realized 60d daily vol of log-returns, annualized.
- Drift: starts at recent realized drift (60d), THEN biased by the brain's score
  for that horizon. A bullish brain pushes drift up; bearish pulls it down.
- We run N=5000 paths and report the 10/25/50/75/90 percentile terminal prices
  and a downsampled percentile band for charting.

Honest framing: this is a stochastic projection, not a prediction.
The brain-conditioned drift only shifts the central tendency — the spread
(uncertainty) is unchanged. So the 80% band tells you the volatility-driven
range; the central path tells you what direction the signal is leaning.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd

from agents.data import get_history


HORIZONS = {
    "1M": 21,    # ~21 trading days
    "3M": 63,
    "6M": 126,
    "1Y": 252,
}

# Long-term gold drift baseline (matches multi-decade gold appreciation ~CPI+).
# We blend this with recent realized drift to avoid runaway extrapolation
# (recent 60d momentum compounded over a year is rarely realistic).
LONG_TERM_DRIFT_ANNUAL = 0.04  # +4%/yr — defensible baseline for gold
REALIZED_WEIGHT = 0.25  # blend: 25% recent drift + 75% long-term anchor

# How much the brain score should shift annualized drift.
# A score of ±100 corresponds to ±DRIFT_SCALE annualized.
DRIFT_SCALE = 0.20  # ±20% annualized at extreme brain conviction


def _signal_to_horizon_score(meters: list[dict], horizon: str) -> tuple[float, float]:
    """Map a horizon meter to (signed_score, confidence)."""
    for m in meters:
        if m["horizon"] == horizon:
            return m["score"], m["confidence"]
    # 6M and 3M aren't directly meters → blend 1M and 1Y
    if horizon == "3M":
        m1 = next((m for m in meters if m["horizon"] == "1M"), None)
        m12 = next((m for m in meters if m["horizon"] == "1Y"), None)
        if m1 and m12:
            return (0.7 * m1["score"] + 0.3 * m12["score"], 0.7 * m1["confidence"] + 0.3 * m12["confidence"])
    if horizon == "6M":
        m1 = next((m for m in meters if m["horizon"] == "1M"), None)
        m12 = next((m for m in meters if m["horizon"] == "1Y"), None)
        if m1 and m12:
            return (0.4 * m1["score"] + 0.6 * m12["score"], 0.4 * m1["confidence"] + 0.6 * m12["confidence"])
    return 0.0, 0.0


@dataclass
class HorizonForecast:
    horizon: str
    days: int
    spot: float
    central: float           # median terminal price
    p10: float
    p25: float
    p75: float
    p90: float
    pct_central: float       # central / spot - 1
    signal_score: float
    signal_confidence: float
    drift_realized_annual: float
    drift_anchored_annual: float
    drift_used_annual: float
    vol_annual: float
    # Downsampled band for charting: list of {t_idx, p10, p25, p50, p75, p90}
    band: list[dict]


def forecast_all(meters: list[dict], n_paths: int = 5000) -> dict:
    df = get_history("GC=F", period="1y", interval="1d").dropna()
    if len(df) < 80:
        return {"error": "not enough history"}
    close = df["Close"].values
    spot = float(close[-1])

    # Realized 60d stats from log-returns
    log_rets = np.diff(np.log(close[-61:]))  # 60 returns
    mu_daily = float(np.mean(log_rets))
    sigma_daily = float(np.std(log_rets, ddof=1))
    mu_annual_realized = mu_daily * 252
    sigma_annual = sigma_daily * np.sqrt(252)

    # Anchor: blend recent realized drift with long-term gold drift to avoid runaway extrapolation
    mu_annual_anchored = REALIZED_WEIGHT * mu_annual_realized + (1 - REALIZED_WEIGHT) * LONG_TERM_DRIFT_ANNUAL

    rng = np.random.default_rng(42)
    out: dict = {"spot": spot, "horizons": [], "vol_annual": round(float(sigma_annual), 4)}

    for label, days in HORIZONS.items():
        score, conf = _signal_to_horizon_score(meters, label)
        # Brain-adjusted drift: anchored + score × confidence × scale.
        drift_shift = (score / 100) * conf * DRIFT_SCALE
        mu_annual_used = mu_annual_anchored + drift_shift
        mu_used_daily = mu_annual_used / 252

        # Simulate paths
        z = rng.standard_normal((n_paths, days))
        # log-returns per step
        log_steps = (mu_used_daily - 0.5 * sigma_daily**2) + sigma_daily * z
        cum_log = np.cumsum(log_steps, axis=1)
        paths = spot * np.exp(cum_log)  # shape (n_paths, days)

        # Terminal percentiles
        terms = paths[:, -1]
        p10, p25, p50, p75, p90 = np.percentile(terms, [10, 25, 50, 75, 90])

        # Build downsampled band (~30 points along the path for charting)
        step = max(1, days // 30)
        band_idxs = list(range(step - 1, days, step))
        if band_idxs[-1] != days - 1:
            band_idxs.append(days - 1)
        band = []
        for idx in band_idxs:
            slice_ = paths[:, idx]
            qs = np.percentile(slice_, [10, 25, 50, 75, 90])
            band.append({
                "t_idx": idx + 1,
                "p10": round(float(qs[0]), 2),
                "p25": round(float(qs[1]), 2),
                "p50": round(float(qs[2]), 2),
                "p75": round(float(qs[3]), 2),
                "p90": round(float(qs[4]), 2),
            })

        out["horizons"].append(asdict(HorizonForecast(
            horizon=label,
            days=days,
            spot=spot,
            central=round(float(p50), 2),
            p10=round(float(p10), 2),
            p25=round(float(p25), 2),
            p75=round(float(p75), 2),
            p90=round(float(p90), 2),
            pct_central=round(float(p50 / spot - 1), 4),
            signal_score=round(float(score), 1),
            signal_confidence=round(float(conf), 2),
            drift_realized_annual=round(mu_annual_realized, 4),
            drift_anchored_annual=round(mu_annual_anchored, 4),
            drift_used_annual=round(mu_annual_used, 4),
            vol_annual=round(float(sigma_annual), 4),
            band=band,
        )))

    return out
