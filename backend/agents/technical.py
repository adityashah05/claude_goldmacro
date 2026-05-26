from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Agent, AgentSignal
from .data import get_history


def _rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(length).mean()
    loss = (-delta.clip(upper=0)).rolling(length).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    return macd, signal, hist


def _atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat(
        [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length).mean()


def _adx(df: pd.DataFrame, length: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """ADX with +DI/-DI. >25 = trending, >40 = strong trend."""
    high, low, close = df["High"], df["Low"], df["Close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    tr = pd.concat([(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1/length, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/length, adjust=False).mean() / atr_.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/length, adjust=False).mean() / atr_.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/length, adjust=False).mean()
    return adx, plus_di, minus_di


def _bbsqueeze(close: pd.Series, length: int = 20, mult: float = 2.0) -> tuple[float, float]:
    """Returns (current_bandwidth, percentile of bandwidth over last 6mo).
    Low percentile = squeeze (breakout setup)."""
    ma = close.rolling(length).mean()
    sd = close.rolling(length).std()
    bw = (2 * mult * sd) / ma  # normalized bandwidth
    pctile = float((bw.iloc[-1] <= bw.tail(126)).sum() / min(126, len(bw)) * 100) if not bw.empty else 50.0
    return float(bw.iloc[-1]), pctile


class TechnicalAgent(Agent):
    """RSI, MACD histogram, breakout vs 20-day high/low."""

    name = "technical"
    primary_horizon = "1W"

    def __init__(self, ticker: str = "GC=F"):
        self.ticker = ticker

    def run(self) -> AgentSignal:
        df = get_history(self.ticker, period="6mo", interval="1d").dropna()
        if len(df) < 60:
            raise ValueError("not enough history")
        close = df["Close"]
        rsi = _rsi(close).iloc[-1]
        macd, sig, hist = _macd(close)
        macd_hist = hist.iloc[-1]
        macd_hist_prev = hist.iloc[-2]
        last = close.iloc[-1]
        hi20 = df["High"].rolling(20).max().iloc[-2]  # prior 20d high (exclude today)
        lo20 = df["Low"].rolling(20).min().iloc[-2]
        atr = _atr(df).iloc[-1]

        # Score components, each in [-100, +100]
        # RSI: 50 → 0, 70 → +60, 30 → -60, extremes counter-trend
        if rsi >= 70:
            rsi_score = 40 - (rsi - 70) * 4  # fade overbought
        elif rsi <= 30:
            rsi_score = -40 + (30 - rsi) * 4
        else:
            rsi_score = (rsi - 50) * 2

        # MACD histogram momentum (sign + acceleration)
        macd_score = float(np.clip(macd_hist / (close.std() * 0.05 + 1e-9) * 50, -100, 100))
        if macd_hist > macd_hist_prev:
            macd_score = min(100, macd_score + 10)
        else:
            macd_score = max(-100, macd_score - 10)

        # Breakout
        if last > hi20:
            breakout_score = min(100, (last - hi20) / atr * 60)
        elif last < lo20:
            breakout_score = max(-100, -(lo20 - last) / atr * 60)
        else:
            # range — score based on position within range (0 = mid)
            mid = (hi20 + lo20) / 2
            breakout_score = (last - mid) / ((hi20 - lo20) / 2 + 1e-9) * 30

        # ADX — trend strength. >25 = trending, scales score in trend direction.
        adx_series, plus_di, minus_di = _adx(df)
        adx_last = float(adx_series.iloc[-1])
        plus_di_last = float(plus_di.iloc[-1])
        minus_di_last = float(minus_di.iloc[-1])
        trend_dir = 1 if plus_di_last > minus_di_last else -1
        # ADX score: 0 below 20, +30 at 30, +50 at 40+, signed by DI direction
        if adx_last < 20:
            adx_score = 0.0
        else:
            adx_score = float(np.clip((adx_last - 20) * 2.5, 0, 50)) * trend_dir

        # Bollinger Band squeeze — low percentile = compression, breakout setup
        bw, bw_pctile = _bbsqueeze(close)
        # Squeeze gives no direction by itself; we BOOST conviction (via confidence) when
        # squeeze coincides with a breakout signal. No score contribution.
        squeeze_active = bw_pctile < 25

        base_score = float(np.mean([rsi_score, macd_score, breakout_score]))
        # Blend ADX in if trend is real
        if abs(adx_score) > 0:
            score = base_score * 0.65 + adx_score * 0.35
        else:
            score = base_score
        score = float(np.clip(score, -100, 100))

        # Confidence: 4 sub-signals now (rsi, macd, breakout, adx)
        signs = [np.sign(x) for x in (rsi_score, macd_score, breakout_score, adx_score) if x != 0]
        agree = abs(sum(signs)) / max(len(signs), 1)
        confidence = 0.35 + 0.55 * agree
        # ADX strong + squeeze breakout = high conviction
        if adx_last > 30 and abs(breakout_score) > 30:
            confidence += 0.1
        if squeeze_active and abs(breakout_score) > 30:
            confidence += 0.05
        confidence = float(min(0.95, confidence))

        rationale = (
            f"RSI={rsi:.1f} ({rsi_score:+.0f}), MACD-hist={macd_hist:+.2f} ({macd_score:+.0f}), "
            f"breakout {last:.1f} vs hi {hi20:.1f}/lo {lo20:.1f} ({breakout_score:+.0f}), "
            f"ADX={adx_last:.0f} +DI={plus_di_last:.0f} -DI={minus_di_last:.0f} ({adx_score:+.0f}). "
            f"BB bw pctile={bw_pctile:.0f}{' [SQUEEZE]' if squeeze_active else ''}."
        )

        return AgentSignal(
            agent=self.name,
            score=score,
            confidence=confidence,
            horizon=self.primary_horizon,
            rationale=rationale,
            metrics={
                "rsi": float(rsi),
                "macd_hist": float(macd_hist),
                "atr": float(atr),
                "hi20": float(hi20),
                "lo20": float(lo20),
                "last": float(last),
                "adx": adx_last,
                "plus_di": plus_di_last,
                "minus_di": minus_di_last,
                "bb_bandwidth": bw,
                "bb_bw_pctile": bw_pctile,
                "squeeze": squeeze_active,
            },
        )
