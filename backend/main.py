from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agents.technical import TechnicalAgent
from agents.moving_avg import MovingAvgAgent
from agents.rates import RatesAgent
from agents.cftc import CFTCAgent
from agents.equity_corr import EquityCorrAgent
from agents.bond_yield import BondYieldAgent
from agents.physical_demand import PhysicalDemandAgent
from agents.intraday import IntradayAgent
from agents.top_bottom import TopBottomAgent
from agents.geopolitics import GeopoliticsAgent
from agents.data import get_history
from brain.regime import classify_regime
from brain.aggregator import build_payload
from calendar_events import upcoming_events
from history import append_snapshot, read_history
from agent_docs import AGENT_DOCS
from forecast import forecast_all
from top_signal import detect_top, detect_bottom, to_dict as top_signal_to_dict
from tradingview import fetch_tradingview
from backtest import load_cached_result, run_backtest

app = FastAPI(title="Gold Dashboard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

AGENTS = [
    TechnicalAgent(),
    IntradayAgent(),
    MovingAvgAgent(),
    RatesAgent(),
    CFTCAgent(),
    EquityCorrAgent(),
    BondYieldAgent(),
    PhysicalDemandAgent(),
    TopBottomAgent(),
    GeopoliticsAgent(),
]

# In-memory cache of the latest snapshot, so /api/forecast doesn't have to
# rerun all 9 agents (especially the slow FinBERT one) every call.
_LAST_PAYLOAD: dict = {}
_LAST_PAYLOAD_AT: float = 0.0
_PAYLOAD_TTL = 30.0  # 30s — frontend refreshes every minute anyway


@app.get("/health")
def health():
    return {"ok": True}


def _build_full_payload() -> dict:
    """Run all agents + regime, build payload, attach calendar, save to history."""
    global _LAST_PAYLOAD, _LAST_PAYLOAD_AT
    import time as _time
    signals = [a.safe_run() for a in AGENTS]
    regime = classify_regime()
    payload = build_payload(signals, regime)
    payload["calendar"] = upcoming_events(limit=8)
    try:
        append_snapshot(payload)
    except Exception:
        pass
    _LAST_PAYLOAD = payload
    _LAST_PAYLOAD_AT = _time.time()
    return payload


def _get_payload_cached() -> dict:
    import time as _time
    if _LAST_PAYLOAD and _time.time() - _LAST_PAYLOAD_AT < _PAYLOAD_TTL:
        return _LAST_PAYLOAD
    return _build_full_payload()


@app.get("/api/snapshot")
def snapshot():
    return _build_full_payload()


@app.get("/api/history")
def history(limit: int = 120):
    """Recent snapshots for sparklines. Returns oldest-first."""
    return {"snapshots": read_history(limit=limit)}


@app.get("/api/agent_docs")
def agent_docs():
    """Static documentation per agent — surfaced in the drill-down modal."""
    return AGENT_DOCS


@app.get("/api/tradingview")
def tradingview():
    """Live TradingView technical-analysis signals for XAU/USD across all TV timeframes.
    Returned scores are in [-100, +100] for compatibility with our gauges.
    Timeframes refer to CANDLE intervals (1m, 1D, 1M=monthly), NOT forecast horizons."""
    return fetch_tradingview()


@app.get("/api/top_signal")
def top_signal(threshold: int = 4):
    """TopSignalDetector — fires when sustained rally shows multi-factor exhaustion.
    Backtest: 100% recall on trending-market tops (incl. 2026-01 ATH, 17d early),
              33% precision (1 in 3 fires is a real top warning).
    Default threshold=4 of 6 conditions."""
    sig = detect_top(threshold=threshold)
    d = top_signal_to_dict(sig)
    d["validation"] = {
        "n_tops_in_5yr": 6,
        "recall_pct": 100.0,
        "precision_pct": 33.3,
        "avg_lead_days": 17,
        "scope": "Trending-market tops (rally ≥15% in prior 90d)",
        "caught_tops": [
            "2023-01-25 (14d early)", "2024-05-20 (3d early)", "2024-10-30 (14d early)",
            "2025-05-06 (21d early)", "2025-10-20 (21d early)", "2026-01-29 ATH (17d early)",
        ],
    }
    return d


@app.get("/api/bottom_signal")
def bottom_signal(threshold: int = 4):
    """BottomSignalDetector — symmetric of top. Fires when sustained decline shows
    multi-factor capitulation (oversold + bullish divergence + lower BB band + selloff
    exhaustion + capitulation volume)."""
    sig = detect_bottom(threshold=threshold)
    d = top_signal_to_dict(sig)
    d["validation"] = {
        "note": "Symmetric to top detector; same composite logic mirrored for bottoms.",
        "scope": "Trending-market bottoms (selloff ≥15% in prior 90d)",
    }
    return d


@app.get("/api/forecast")
def forecast():
    """Monte Carlo price forecast — drift conditioned on current brain meters."""
    payload = _get_payload_cached()
    return forecast_all(payload["meters"])


@app.get("/api/backtest")
def backtest(refresh: bool = False):
    """Return cached walk-forward backtest tearsheet.
    Set refresh=true to re-run (slow: 2-5 min)."""
    if refresh:
        return run_backtest()
    cached = load_cached_result()
    if cached is None:
        return {"status": "not_run", "message": "Run with ?refresh=true to compute"}
    return cached


@app.get("/api/regime_accuracy")
def regime_accuracy():
    """Per-month: actual gold regime (bull/bear/sideways) vs model 1M call.
    Frontend uses this for the 'how often did the model identify the regime' view.

    Definition:
      - Month return ≥ +3%  → BULL
      - Month return ≤ −3%  → BEAR
      - Otherwise            → SIDEWAYS
    Model call at the START of each month is taken from the backtest snapshot
    closest to month-start (within 5 business days).
    """
    import pandas as pd
    from agents.data import _load_wide

    cached = load_cached_result()
    if cached is None:
        return {"status": "not_run", "message": "Run backtest first"}

    gold = _load_wide("GC=F", interval="1d")
    if gold.empty:
        return {"error": "no gold history"}
    closes = gold["Close"]

    # Build month-start to month-end map (calendar months Jan 2023 onward)
    by_month: dict[str, dict] = {}
    months = pd.date_range("2023-01-01", pd.Timestamp.today(), freq="MS")
    for m_start in months:
        m_end = (m_start + pd.offsets.MonthEnd(0)).normalize()
        if m_end >= closes.index[-1]:
            continue
        # Nearest trading day on/after m_start
        try:
            start_idx = closes.index.get_indexer([m_start], method="bfill")[0]
            end_idx = closes.index.get_indexer([m_end], method="pad")[0]
        except Exception:
            continue
        if start_idx < 0 or end_idx <= start_idx:
            continue
        start_px = float(closes.iloc[start_idx])
        end_px = float(closes.iloc[end_idx])
        ret_pct = (end_px / start_px - 1) * 100
        if ret_pct >= 3:
            actual = "BULL"
        elif ret_pct <= -3:
            actual = "BEAR"
        else:
            actual = "SIDEWAYS"
        by_month[m_start.strftime("%Y-%m")] = {
            "month": m_start.strftime("%Y-%m"),
            "start_date": str(closes.index[start_idx].date()),
            "start_price": round(start_px, 2),
            "end_price": round(end_px, 2),
            "return_pct": round(ret_pct, 2),
            "actual_regime": actual,
            "model_signal": None,
            "model_call": None,
            "model_confidence": None,
            "verdict": None,
        }

    # Find the model's 1M call closest to each month start
    snaps_by_date = {pd.Timestamp(s["date"]): s for s in cached["raw_meters"]}
    for m_key, m_data in by_month.items():
        m_start = pd.Timestamp(m_data["start_date"])
        # Find snapshot within ±5 business days
        best = None
        best_gap = None
        for sd, snap in snaps_by_date.items():
            gap = abs((sd - m_start).days)
            if gap <= 7 and (best is None or gap < best_gap):
                best = snap
                best_gap = gap
        if best is None:
            continue
        m_meter = best["meters"].get("1M")
        if not m_meter:
            continue
        score = m_meter["score"]
        conf = m_meter["confidence"]
        if score > 25:
            call = "BULL"
        elif score < -25:
            call = "BEAR"
        else:
            call = "NEUTRAL"
        m_data["model_signal"] = round(score, 1)
        m_data["model_call"] = call
        m_data["model_confidence"] = round(conf, 2)

        # Verdict
        actual = m_data["actual_regime"]
        if call == "NEUTRAL":
            m_data["verdict"] = "neutral" if actual == "SIDEWAYS" else "neutral-missed"
        elif call == actual:
            m_data["verdict"] = "correct"
        elif call == "BULL" and actual == "BEAR":
            m_data["verdict"] = "wrong"
        elif call == "BEAR" and actual == "BULL":
            m_data["verdict"] = "wrong"
        else:
            # E.g. called BULL when SIDEWAYS (not catastrophic — partial credit)
            m_data["verdict"] = "soft-wrong"

    rows = sorted(by_month.values(), key=lambda r: r["month"])

    # Per-year accuracy stats
    by_year: dict[str, dict] = {}
    for r in rows:
        y = r["month"][:4]
        if y not in by_year:
            by_year[y] = {
                "year": y, "n_months": 0,
                "n_correct": 0, "n_wrong": 0, "n_soft_wrong": 0,
                "n_neutral": 0, "n_neutral_missed": 0,
                "n_actual_bull": 0, "n_actual_bear": 0, "n_actual_sideways": 0,
                "n_called_bull": 0, "n_called_bear": 0, "n_called_neutral": 0,
            }
        if r["actual_regime"] == "BULL": by_year[y]["n_actual_bull"] += 1
        elif r["actual_regime"] == "BEAR": by_year[y]["n_actual_bear"] += 1
        else: by_year[y]["n_actual_sideways"] += 1
        if r["model_call"] == "BULL": by_year[y]["n_called_bull"] += 1
        elif r["model_call"] == "BEAR": by_year[y]["n_called_bear"] += 1
        elif r["model_call"] == "NEUTRAL": by_year[y]["n_called_neutral"] += 1
        if r["verdict"] == "correct": by_year[y]["n_correct"] += 1
        elif r["verdict"] == "wrong": by_year[y]["n_wrong"] += 1
        elif r["verdict"] == "soft-wrong": by_year[y]["n_soft_wrong"] += 1
        elif r["verdict"] == "neutral": by_year[y]["n_neutral"] += 1
        elif r["verdict"] == "neutral-missed": by_year[y]["n_neutral_missed"] += 1
        by_year[y]["n_months"] += 1
    for y, stats in by_year.items():
        n = stats["n_months"] or 1
        # Strict accuracy: only "correct" calls
        stats["strict_accuracy_pct"] = round(stats["n_correct"] / n * 100, 1)
        # Useful calls = correct OR appropriate neutral
        stats["useful_pct"] = round((stats["n_correct"] + stats["n_neutral"]) / n * 100, 1)
        # Hard wrong = directional call opposite to actual
        stats["hard_wrong_pct"] = round(stats["n_wrong"] / n * 100, 1)

    return {
        "months": rows,
        "by_year": list(by_year.values()),
        "definitions": {
            "BULL": "month return ≥ +3%",
            "BEAR": "month return ≤ −3%",
            "SIDEWAYS": "between −3% and +3%",
            "correct": "model directional call matches actual",
            "wrong": "model said BULL when BEAR, or vice versa (catastrophic)",
            "soft-wrong": "model said directional but actual was sideways (overreached)",
            "neutral": "model said NEUTRAL and actual was SIDEWAYS (appropriate)",
            "neutral-missed": "model said NEUTRAL but actual moved >3% (missed a move)",
        },
    }


@app.get("/api/replay")
def replay():
    """List all backtest evaluation dates with their signals + forward returns.
    Frontend uses this for the 'pick a date and see what the model said' panel."""
    import pandas as pd
    from agents.data import _load_wide
    cached = load_cached_result()
    if cached is None:
        return {"status": "not_run", "message": "Run /api/backtest?refresh=true first"}

    gold = _load_wide("GC=F", interval="1d")
    if gold.empty:
        return {"error": "no gold history"}
    closes = gold["Close"]

    out_rows = []
    for row in cached["raw_meters"]:
        d = pd.Timestamp(row["date"])
        try:
            entry_idx = closes.index.get_indexer([d], method="pad")[0]
            if entry_idx < 0:
                continue
            entry = float(closes.iloc[entry_idx])
            def _fwd(days):
                if entry_idx + days >= len(closes):
                    return None
                return round((float(closes.iloc[entry_idx + days]) / entry - 1) * 100, 2)
            out_rows.append({
                "date": row["date"],
                "price": round(entry, 2),
                "meters": row["meters"],
                "fwd_1w_pct": _fwd(5),
                "fwd_1m_pct": _fwd(21),
                "fwd_3m_pct": _fwd(63),
                "fwd_1y_pct": _fwd(252),
            })
        except Exception:
            continue

    # Find key events
    ath_date = closes.idxmax()
    ath_price = float(closes.max())
    atl_date = closes.idxmin()

    # Notable past events for quick-pick
    quick_picks = [
        {"label": "ATH", "date": ath_date.date().isoformat(), "note": f"All-time high ${ath_price:.0f}"},
        {"label": "2023 bull start", "date": "2023-01-04", "note": "Start of 2023 rally from ~$1850"},
        {"label": "2023 Apr peak", "date": "2023-05-03", "note": "Local top before consolidation"},
        {"label": "2024 break $2100", "date": "2024-03-01", "note": "Breakout above multi-year resistance"},
        {"label": "2025 mid run", "date": "2025-04-01", "note": "Continuing parabolic move"},
    ]
    return {"snapshots": out_rows, "quick_picks": quick_picks}


@app.get("/api/chart")
def chart(interval: str = "1h", period: str = "30d"):
    """Returns OHLC bars + key levels for the chart panel."""
    df = get_history("GC=F", period=period, interval=interval).dropna()
    if df.empty:
        return {"bars": [], "levels": {}}
    bars = [
        {
            "t": idx.isoformat(),
            "o": float(row["Open"]),
            "h": float(row["High"]),
            "l": float(row["Low"]),
            "c": float(row["Close"]),
        }
        for idx, row in df.iterrows()
    ]
    # key levels: MAs and 20-bar high/low
    closes = df["Close"]
    levels = {
        "ma20": float(closes.rolling(20).mean().iloc[-1]) if len(closes) >= 20 else None,
        "ma50": float(closes.rolling(50).mean().iloc[-1]) if len(closes) >= 50 else None,
        "hi20": float(df["High"].rolling(20).max().iloc[-1]),
        "lo20": float(df["Low"].rolling(20).min().iloc[-1]),
        "last": float(closes.iloc[-1]),
    }
    return {"bars": bars, "levels": levels, "interval": interval}


if __name__ == "__main__":
    import json
    payload = snapshot()
    print(json.dumps(payload, indent=2, default=str))
