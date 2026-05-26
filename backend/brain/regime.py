"""Regime classifier — gold behaving as safe haven vs risk asset.

Method: rolling 30d correlation of gold with SPX and DXY, plus VIX level.
- High gold + falling SPX + high VIX → SAFE_HAVEN
- High gold + rising SPX + low VIX → RISK_ASSET (debasement/momentum bid)
- Gold inversely tracking DXY/yields strongly → INFLATION_HEDGE
- Otherwise → MIXED
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from agents.data import get_history


@dataclass
class RegimeResult:
    regime: str
    confidence: float
    rationale: str
    metrics: dict


def classify_regime() -> RegimeResult:
    gold = get_history("GC=F", period="6mo", interval="1d")["Close"].dropna()
    spx = get_history("^GSPC", period="6mo", interval="1d")["Close"].dropna()
    dxy = get_history("DX-Y.NYB", period="6mo", interval="1d")["Close"].dropna()
    vix = get_history("^VIX", period="6mo", interval="1d")["Close"].dropna()

    df = pd.concat([gold, spx, dxy, vix], axis=1, keys=["gold", "spx", "dxy", "vix"]).dropna()
    rets = df[["gold", "spx", "dxy"]].pct_change().dropna()
    window = 30
    if len(rets) < window:
        return RegimeResult("UNKNOWN", 0.0, "insufficient history", {})

    corr_gold_spx = rets["gold"].rolling(window).corr(rets["spx"]).iloc[-1]
    corr_gold_dxy = rets["gold"].rolling(window).corr(rets["dxy"]).iloc[-1]
    vix_last = df["vix"].iloc[-1]
    vix_pctile = (df["vix"].rank(pct=True).iloc[-1]) * 100
    gold_20d_ret = df["gold"].iloc[-1] / df["gold"].iloc[-20] - 1
    spx_20d_ret = df["spx"].iloc[-1] / df["spx"].iloc[-20] - 1

    # Decision rules
    if vix_pctile > 75 and gold_20d_ret > 0 and spx_20d_ret < 0:
        regime = "SAFE_HAVEN"
        conf = 0.85
    elif corr_gold_spx > 0.4 and gold_20d_ret > 0 and spx_20d_ret > 0:
        regime = "RISK_ASSET"
        conf = 0.7
    elif corr_gold_dxy < -0.5:
        regime = "INFLATION_HEDGE"
        conf = 0.7
    else:
        regime = "MIXED"
        conf = 0.5

    rationale = (
        f"30d corr gold↔SPX={corr_gold_spx:+.2f}, gold↔DXY={corr_gold_dxy:+.2f}, "
        f"VIX={vix_last:.1f} ({vix_pctile:.0f}th pctile 6mo), "
        f"20d returns: gold {gold_20d_ret*100:+.1f}%, SPX {spx_20d_ret*100:+.1f}% → {regime}"
    )

    return RegimeResult(
        regime=regime,
        confidence=conf,
        rationale=rationale,
        metrics={
            "corr_gold_spx_30d": float(corr_gold_spx),
            "corr_gold_dxy_30d": float(corr_gold_dxy),
            "vix": float(vix_last),
            "vix_pctile_6mo": float(vix_pctile),
            "gold_ret_20d_pct": float(gold_20d_ret * 100),
            "spx_ret_20d_pct": float(spx_20d_ret * 100),
        },
    )


# How the brain reweights agents per regime. Missing agents default to 1.0.
REGIME_WEIGHTS: dict[str, dict[str, float]] = {
    "SAFE_HAVEN": {
        "technical": 0.9, "moving_avg": 1.0, "rates": 0.8,
        "cftc": 1.0, "equity_corr": 1.4, "bond_yield": 1.2,
        "physical_demand": 1.2, "geopolitics": 1.4, "top_bottom": 0.8,
    },
    "RISK_ASSET": {
        "technical": 1.2, "moving_avg": 1.1, "rates": 0.6,
        "cftc": 1.1, "equity_corr": 0.7, "bond_yield": 0.6,
        "physical_demand": 0.9, "geopolitics": 0.7, "top_bottom": 1.3,
    },
    "INFLATION_HEDGE": {
        "technical": 0.8, "moving_avg": 1.0, "rates": 1.3,
        "cftc": 0.9, "equity_corr": 0.6, "bond_yield": 1.4,
        "physical_demand": 1.2, "geopolitics": 0.8, "top_bottom": 1.1,
    },
    "MIXED": {},
    "UNKNOWN": {},
}
