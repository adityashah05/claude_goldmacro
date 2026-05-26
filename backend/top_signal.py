"""TopSignalDetector — fires a binary EXIT warning when a sustained rally
shows multiple signs of exhaustion.

Distinct from TopBottomAgent in two ways:
  1. Output is a BINARY signal (FIRE or quiet) with reasons, not a -100..+100 score.
  2. It does not feed the trade-direction brain — it's an OVERLAY warning that
     should be combined with a trailing stop. Use for "reduce/exit longs", not
     to flip short.

Composite logic — fires when ≥ 3 of these are true (tunable threshold):
  A. Stretched from 200DMA: |last - MA200| / ATR ≥ 5
  B. RSI(14) ≥ 72 (overbought) OR bearish RSI divergence on last 25 bars
  C. Bollinger %B ≥ 1.0 (price above upper band) in last 5 sessions
  D. Sustained rally: price > MA50 for ≥ 20 of last 30 sessions AND
     gain from 90d low ≥ 15%
  E. Momentum slowdown: rate-of-change is decelerating
     (10-day ROC is lower than 30-day ROC despite higher highs)
  F. Volume climax: volume z-score ≥ 1.5 with intraday range expansion
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from agents.data import get_history
from agents.technical import _rsi, _atr


@dataclass
class TopSignal:
    fired: bool
    n_conditions_true: int
    threshold: int
    reasons: list[str]
    metrics: dict


def _percent_b(close: pd.Series, length: int = 20, mult: float = 2.0) -> pd.Series:
    ma = close.rolling(length).mean()
    sd = close.rolling(length).std()
    upper = ma + mult * sd
    lower = ma - mult * sd
    return (close - lower) / (upper - lower).replace(0, np.nan)


def _rsi_bearish_divergence(close: pd.Series, rsi: pd.Series, lookback: int = 25) -> bool:
    if len(close) < lookback + 1:
        return False
    rc = close.iloc[-lookback:]
    rr = rsi.iloc[-lookback:]
    if rc.isna().any() or rr.isna().any():
        return False
    pmax = int(rc.values.argmax())
    rmax = int(rr.values.argmax())
    # Recent price high (last 8 bars)
    if pmax < lookback - 8:
        return False
    # RSI peak is older AND meaningfully lower at price peak
    if rmax >= pmax - 3:
        return False
    return float(rr.iloc[rmax] - rr.iloc[pmax]) > 5


def detect_top(ticker: str = "GC=F", threshold: int = 3) -> TopSignal:
    """Run the detector on the latest data. Threshold = number of conditions
    that must be true to fire."""
    df = get_history(ticker, period="2y", interval="1d").dropna()
    if len(df) < 220:
        return TopSignal(False, 0, threshold, ["insufficient history"], {})

    close = df["Close"]
    last = float(close.iloc[-1])
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    atr = float(_atr(df, 14).iloc[-1])

    # --- A. Stretch from 200DMA ---
    stretch_atr = (last - float(ma200.iloc[-1])) / max(atr, 1e-6)
    cond_a = bool(stretch_atr >= 5)

    # --- B. RSI overbought OR bearish divergence ---
    rsi = _rsi(close, 14)
    rsi_last = float(rsi.iloc[-1])
    cond_b_overbought = bool(rsi_last >= 72)
    cond_b_divergence = bool(_rsi_bearish_divergence(close, rsi, 25))
    cond_b = bool(cond_b_overbought or cond_b_divergence)

    # --- C. Bollinger %B extreme in last 5 sessions ---
    pct_b = _percent_b(close)
    recent_pb = pct_b.iloc[-5:]
    cond_c = bool((recent_pb >= 1.0).any().item() if hasattr((recent_pb >= 1.0).any(), 'item') else (recent_pb >= 1.0).any())
    max_pb = float(recent_pb.max()) if not recent_pb.isna().all() else 0.0

    # --- D. Sustained rally ---
    last_30 = close.iloc[-30:]
    last_90 = close.iloc[-90:]
    above_ma50_count = int((last_30.values > ma50.iloc[-30:].values).sum())
    pct_from_90d_low = (last / float(last_90.min()) - 1) * 100
    cond_d = bool(above_ma50_count >= 20 and pct_from_90d_low >= 15)

    # --- E. Momentum slowdown (10d ROC < 30d ROC despite price still rising) ---
    roc_10 = (last / float(close.iloc[-11]) - 1) * 100 if len(close) >= 11 else 0
    roc_30 = (last / float(close.iloc[-31]) - 1) * 100 if len(close) >= 31 else 0
    # Slowdown: short-term momentum lower than long-term despite uptrend
    cond_e = bool((roc_30 > 5) and (roc_10 < roc_30 * 0.5))

    # --- F. Volume climax ---
    vol_z = 0.0
    range_expanded = False
    if "Volume" in df.columns and not df["Volume"].isna().all():
        vol = df["Volume"].astype(float).tail(20)
        v_mean = vol.mean()
        v_std = vol.std(ddof=1)
        if v_std > 0:
            vol_z = float((vol.iloc[-1] - v_mean) / v_std)
        if len(df) >= 21:
            recent_range = float(df["High"].iloc[-1] - df["Low"].iloc[-1])
            avg_range = float((df["High"] - df["Low"]).iloc[-20:].mean())
            range_expanded = bool(recent_range > avg_range * 1.4)
    cond_f = bool(vol_z >= 1.5 and range_expanded)

    reasons = []
    if cond_a: reasons.append(f"stretched {stretch_atr:+.1f} ATR from 200DMA")
    if cond_b_overbought: reasons.append(f"RSI {rsi_last:.0f} overbought")
    if cond_b_divergence: reasons.append("RSI bearish divergence vs price")
    if cond_c: reasons.append(f"BB %B touched upper band (peak {max_pb:.2f})")
    if cond_d: reasons.append(f"rally extended: {above_ma50_count}/30d above MA50, +{pct_from_90d_low:.1f}% off 90d low")
    if cond_e: reasons.append(f"momentum slowdown: 10d ROC {roc_10:.1f}% vs 30d {roc_30:.1f}%")
    if cond_f: reasons.append(f"volume climax: z={vol_z:.1f} + range expansion")

    n_true = sum([cond_a, cond_b, cond_c, cond_d, cond_e, cond_f])
    fired = n_true >= threshold

    return TopSignal(
        fired=fired,
        n_conditions_true=n_true,
        threshold=threshold,
        reasons=reasons,
        metrics={
            "stretch_atr": round(stretch_atr, 2),
            "rsi": round(rsi_last, 1),
            "rsi_divergence": cond_b_divergence,
            "max_pct_b_5d": round(max_pb, 3),
            "days_above_ma50_in_30": above_ma50_count,
            "pct_from_90d_low": round(pct_from_90d_low, 2),
            "roc_10d_pct": round(roc_10, 2),
            "roc_30d_pct": round(roc_30, 2),
            "volume_z": round(vol_z, 2),
            "range_expanded": range_expanded,
            "conditions": {
                "A_stretched": cond_a,
                "B_overbought_or_divergence": cond_b,
                "C_bb_extreme": cond_c,
                "D_sustained_rally": cond_d,
                "E_momentum_slowdown": cond_e,
                "F_volume_climax": cond_f,
            },
        },
    )


def to_dict(sig: TopSignal) -> dict:
    return asdict(sig)


def detect_bottom(ticker: str = "GC=F", threshold: int = 3) -> TopSignal:
    """Mirror of detect_top — fires when sustained DECLINE shows multi-factor
    capitulation: stretched DOWN from 200DMA, RSI oversold + bullish divergence,
    BB %B < 0, sustained selloff, momentum slowdown to downside, volume capitulation."""
    df = get_history(ticker, period="2y", interval="1d").dropna()
    if len(df) < 220:
        return TopSignal(False, 0, threshold, ["insufficient history"], {})

    close = df["Close"]
    last = float(close.iloc[-1])
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    atr = float(_atr(df, 14).iloc[-1])

    # A. Stretched DOWN
    stretch_atr = (last - float(ma200.iloc[-1])) / max(atr, 1e-6)
    cond_a = bool(stretch_atr <= -5)

    # B. RSI oversold OR bullish divergence
    rsi = _rsi(close, 14)
    rsi_last = float(rsi.iloc[-1])
    cond_b_oversold = bool(rsi_last <= 28)
    # Bullish divergence: price makes lower low but RSI makes higher low
    cond_b_divergence = False
    lookback = 25
    if len(close) >= lookback + 1:
        rc = close.iloc[-lookback:]
        rr = rsi.iloc[-lookback:]
        if not (rc.isna().any() or rr.isna().any()):
            pmin = int(rc.values.argmin())
            rmin = int(rr.values.argmin())
            if pmin >= lookback - 8 and rmin < pmin - 3:
                if float(rr.iloc[pmin] - rr.iloc[rmin]) > 5:
                    cond_b_divergence = True
    cond_b = bool(cond_b_oversold or cond_b_divergence)

    # C. BB %B below 0 in last 5 sessions
    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    pct_b = (close - (ma20 - 2 * sd20)) / ((ma20 + 2 * sd20) - (ma20 - 2 * sd20)).replace(0, float("nan"))
    recent_pb = pct_b.iloc[-5:]
    cond_c = bool((recent_pb <= 0.0).any().item() if hasattr((recent_pb <= 0.0).any(), 'item') else (recent_pb <= 0.0).any())
    min_pb = float(recent_pb.min()) if not recent_pb.isna().all() else 0.0

    # D. Sustained selloff
    last_30 = close.iloc[-30:]
    last_90 = close.iloc[-90:]
    below_ma50_count = int((last_30.values < ma50.iloc[-30:].values).sum())
    pct_from_90d_hi = (last / float(last_90.max()) - 1) * 100  # negative
    cond_d = bool(below_ma50_count >= 20 and pct_from_90d_hi <= -15)

    # E. Downside momentum exhaustion (10d ROC less negative than 30d ROC)
    roc_10 = (last / float(close.iloc[-11]) - 1) * 100 if len(close) >= 11 else 0
    roc_30 = (last / float(close.iloc[-31]) - 1) * 100 if len(close) >= 31 else 0
    cond_e = bool((roc_30 < -5) and (roc_10 > roc_30 * 0.5))

    # F. Capitulation volume on a down move
    vol_z = 0.0
    range_expanded = False
    if "Volume" in df.columns and not df["Volume"].isna().all():
        vol = df["Volume"].astype(float).tail(20)
        v_mean = vol.mean()
        v_std = vol.std(ddof=1)
        if v_std > 0:
            vol_z = float((vol.iloc[-1] - v_mean) / v_std)
        if len(df) >= 21:
            recent_range = float(df["High"].iloc[-1] - df["Low"].iloc[-1])
            avg_range = float((df["High"] - df["Low"]).iloc[-20:].mean())
            range_expanded = bool(recent_range > avg_range * 1.4)
    price_chg_2d = (close.iloc[-1] / close.iloc[-3] - 1) * 100
    cond_f = bool(vol_z >= 1.5 and range_expanded and price_chg_2d < 0)

    reasons = []
    if cond_a: reasons.append(f"stretched {stretch_atr:+.1f} ATR BELOW 200DMA")
    if cond_b_oversold: reasons.append(f"RSI {rsi_last:.0f} oversold")
    if cond_b_divergence: reasons.append("RSI bullish divergence vs price")
    if cond_c: reasons.append(f"BB %B touched lower band (min {min_pb:.2f})")
    if cond_d: reasons.append(f"selloff sustained: {below_ma50_count}/30d below MA50, {pct_from_90d_hi:.1f}% off 90d high")
    if cond_e: reasons.append(f"downside momentum slowing: 10d {roc_10:.1f}% vs 30d {roc_30:.1f}%")
    if cond_f: reasons.append(f"capitulation: volz {vol_z:.1f}, 2d {price_chg_2d:+.1f}%")

    n_true = sum([cond_a, cond_b, cond_c, cond_d, cond_e, cond_f])
    fired = n_true >= threshold

    return TopSignal(
        fired=fired,
        n_conditions_true=n_true,
        threshold=threshold,
        reasons=reasons,
        metrics={
            "stretch_atr": round(stretch_atr, 2),
            "rsi": round(rsi_last, 1),
            "rsi_divergence_bullish": cond_b_divergence,
            "min_pct_b_5d": round(min_pb, 3),
            "days_below_ma50_in_30": below_ma50_count,
            "pct_from_90d_high": round(pct_from_90d_hi, 2),
            "roc_10d_pct": round(roc_10, 2),
            "roc_30d_pct": round(roc_30, 2),
            "volume_z": round(vol_z, 2),
            "range_expanded": range_expanded,
            "conditions": {
                "A_stretched_down": cond_a,
                "B_oversold_or_divergence": cond_b,
                "C_bb_lower": cond_c,
                "D_sustained_selloff": cond_d,
                "E_downside_exhaustion": cond_e,
                "F_capitulation_volume": cond_f,
            },
        },
    )
