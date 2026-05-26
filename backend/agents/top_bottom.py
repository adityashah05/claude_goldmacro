"""TopBottomAgent — contrarian extreme detector.

Designed to FIGHT the trend-following agents at price extremes, where
the trend signals are systematically wrong (calling BUY into blow-off tops).

Outputs strong contrarian signal only when extreme conditions are present;
near-zero output (low confidence) most of the time. This way it's quiet during
normal trends and loud at turning points.

Sub-signals:
  1. Stretch from 200DMA in ATR units (>4 = stretched, >7 = extreme)
  2. RSI bearish/bullish divergence on last 20 bars
  3. Bollinger %B extremes (>1 = above upper band, <0 = below lower)
  4. Volume climax (vol z-score > 2 on a price spike)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Agent, AgentSignal
from .data import get_history
from .technical import _rsi, _atr


def _percent_b(close: pd.Series, length: int = 20, mult: float = 2.0) -> float:
    ma = close.rolling(length).mean()
    sd = close.rolling(length).std()
    upper = ma + mult * sd
    lower = ma - mult * sd
    last = float(close.iloc[-1])
    return float((last - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1] + 1e-9))


def _divergence(close: pd.Series, rsi: pd.Series, lookback: int = 20) -> tuple[str, float]:
    """Detect bullish/bearish RSI divergence in the last `lookback` bars.
    Returns (kind, magnitude) where kind ∈ {'bearish', 'bullish', 'none'}."""
    recent_close = close.iloc[-lookback:]
    recent_rsi = rsi.iloc[-lookback:]
    if recent_close.isna().any() or recent_rsi.isna().any():
        return "none", 0.0
    # Bearish divergence: price makes new high in last 5 bars, RSI doesn't
    price_max_pos = int(recent_close.values.argmax())
    rsi_max_pos = int(recent_rsi.values.argmax())
    if price_max_pos >= lookback - 5:  # recent high
        if rsi_max_pos < price_max_pos - 3:
            rsi_gap = float(recent_rsi.iloc[rsi_max_pos] - recent_rsi.iloc[price_max_pos])
            if rsi_gap > 5:
                return "bearish", min(rsi_gap, 25.0)
    # Bullish divergence: price makes new low, RSI doesn't
    price_min_pos = int(recent_close.values.argmin())
    rsi_min_pos = int(recent_rsi.values.argmin())
    if price_min_pos >= lookback - 5:
        if rsi_min_pos < price_min_pos - 3:
            rsi_gap = float(recent_rsi.iloc[price_min_pos] - recent_rsi.iloc[rsi_min_pos])
            if rsi_gap > 5:
                return "bullish", min(rsi_gap, 25.0)
    return "none", 0.0


class TopBottomAgent(Agent):
    name = "top_bottom"
    primary_horizon = "1W"

    def __init__(self, ticker: str = "GC=F"):
        self.ticker = ticker

    def run(self) -> AgentSignal:
        df = get_history(self.ticker, period="2y", interval="1d").dropna()
        if len(df) < 220:
            raise ValueError("not enough history")

        close = df["Close"]
        last = float(close.iloc[-1])
        ma200 = float(close.rolling(200).mean().iloc[-1])
        atr = float(_atr(df, 14).iloc[-1])

        # 1) Stretch from 200DMA in ATR units
        stretch_atr = (last - ma200) / max(atr, 1e-6)
        # Tightened: 5 ATR = mildly stretched (small signal), 8+ = strong reversal call
        if stretch_atr > 5:
            stretch_score = -float(np.clip((stretch_atr - 5) * 18, 0, 100))
        elif stretch_atr < -5:
            stretch_score = float(np.clip((-stretch_atr - 5) * 18, 0, 100))
        else:
            stretch_score = 0.0

        # 2) RSI divergence
        rsi = _rsi(close, 14)
        rsi_last = float(rsi.iloc[-1])
        div_kind, div_mag = _divergence(close, rsi, lookback=25)
        if div_kind == "bearish":
            divergence_score = -float(div_mag * 2.4)  # max ≈ -60
        elif div_kind == "bullish":
            divergence_score = float(div_mag * 2.4)
        else:
            divergence_score = 0.0

        # 3) Bollinger %B extremes
        pct_b = _percent_b(close)
        if pct_b > 1:
            bb_score = -float(np.clip((pct_b - 1) * 70, 0, 50))
        elif pct_b < 0:
            bb_score = float(np.clip(-pct_b * 70, 0, 50))
        else:
            bb_score = 0.0

        # 4) Volume climax — volume z-score > 2 with a price spike
        vol_z = 0.0
        if "Volume" in df.columns and not df["Volume"].isna().all():
            vol = df["Volume"].astype(float)
            v_mean = vol.tail(20).mean()
            v_std = vol.tail(20).std(ddof=1)
            if v_std > 0:
                vol_z = float((vol.iloc[-1] - v_mean) / v_std)
        price_chg_2d = (close.iloc[-1] / close.iloc[-3] - 1) * 100
        climax_score = 0.0
        if vol_z > 2 and abs(price_chg_2d) > 1.5:
            # high volume + strong price move = potential climax (contrarian)
            climax_score = -np.sign(price_chg_2d) * min(35, vol_z * 12)

        # Aggregate raw sum
        raw_score = stretch_score + divergence_score + bb_score + climax_score
        # Confluence gate: require at least 2 sub-signals to AGREE in sign before
        # the agent will produce a meaningful score. This kills the "false fire"
        # problem where a single mildly-stretched reading shorts a healthy trend.
        non_zero = [(s, x) for s, x in (
            ("stretch", stretch_score), ("div", divergence_score),
            ("bb", bb_score), ("climax", climax_score),
        ) if abs(x) > 5]
        signs = [np.sign(v) for _, v in non_zero]
        n_aligned = abs(sum(signs))  # how many vote together
        if len(non_zero) < 2 or n_aligned < 2:
            score = float(raw_score * 0.3)  # dampened to near-zero
        else:
            score = float(np.clip(raw_score, -100, 100))

        score = float(np.clip(score, -100, 100))

        # Confidence: high only when score is meaningfully extreme AND multi-signal.
        abs_score = abs(score)
        if abs_score < 25:
            confidence = 0.20  # very quiet
        elif n_aligned >= 3:
            confidence = float(min(0.95, 0.50 + abs_score / 200))
        else:
            confidence = float(min(0.75, 0.35 + abs_score / 250))

        rationale = (
            f"Stretch {stretch_atr:+.1f} ATR from 200DMA ({stretch_score:+.0f}). "
            f"RSI {rsi_last:.0f} {'BEAR-DIV' if div_kind=='bearish' else 'BULL-DIV' if div_kind=='bullish' else 'no div'} "
            f"({divergence_score:+.0f}). "
            f"BB %B={pct_b:.2f} ({bb_score:+.0f}). "
            f"VolZ {vol_z:+.1f}, 2d chg {price_chg_2d:+.1f}% climax ({climax_score:+.0f}). "
            f"{'[EXTREME — fade trend]' if abs_score > 60 else '[stretched]' if abs_score > 25 else '[normal — quiet]'}"
        )

        return AgentSignal(
            agent=self.name,
            score=score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "stretch_atr": round(stretch_atr, 2),
                "stretch_score": round(stretch_score, 1),
                "rsi": round(rsi_last, 1),
                "divergence": div_kind,
                "divergence_magnitude": round(div_mag, 1),
                "bb_percent_b": round(pct_b, 3),
                "volume_z": round(vol_z, 2),
                "price_chg_2d_pct": round(price_chg_2d, 2),
                "regime": "EXTREME" if abs_score > 60 else "STRETCHED" if abs_score > 25 else "NORMAL",
            },
        )
