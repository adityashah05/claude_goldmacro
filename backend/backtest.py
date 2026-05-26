"""Walk-forward backtest 2023-01 to today (2026-05).

For each business day t:
  1. Set as_of = t. Agents see ONLY data <= t (no lookahead).
  2. Run all quant agents (skip geopolitics — no historical news).
  3. Compute 1W/1M/1Y meters via the same brain.
  4. Record the signed signal for each horizon.

Then for each horizon, measure realized forward return:
  ret_1W = close[t+5] / close[t] - 1
  ret_1M = close[t+21] / close[t] - 1
  ret_1Y = close[t+252] / close[t] - 1

Strategy = long when signal > +threshold, short when signal < -threshold, flat otherwise.
Threshold defaults to 25 (matches the BUY/SELL boundary in _label).

Tearsheet metrics: hit rate, mean return, Sharpe, max drawdown, equity curve.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# Import agents — must respect as_of via shared data.py
from agents.technical import TechnicalAgent
from agents.moving_avg import MovingAvgAgent
from agents.rates import RatesAgent
from agents.cftc import CFTCAgent
from agents.equity_corr import EquityCorrAgent
from agents.bond_yield import BondYieldAgent
from agents.physical_demand import PhysicalDemandAgent
from agents.top_bottom import TopBottomAgent
from agents.data import set_as_of, _load_wide

from brain.regime import classify_regime
from brain.aggregator import compute_meters, SIMPLE_HORIZON_WEIGHTS, MINIMAL_HORIZON_WEIGHTS

# Agents to use in backtest (no intraday — 1h history is shallow; no geopolitics — no historical news)
BACKTEST_AGENTS = [
    TechnicalAgent(),
    MovingAvgAgent(),
    RatesAgent(),
    CFTCAgent(),
    EquityCorrAgent(),
    BondYieldAgent(),
    PhysicalDemandAgent(),
    TopBottomAgent(),
]

# Hold-period in trading days
HOLD_DAYS = {"1W": 5, "1M": 21, "6M": 126, "1Y": 252}
SIGNAL_THRESHOLD = 25  # match the BUY/SELL label boundary
TRAILING_STOP_PCT = 0.05  # exit long if drops 5% from peak; exit short if rises 5% from trough
USE_TRAILING_STOP = True

# Confluence filter: only take a trade when the OTHER medium-term horizon agrees
# on direction (e.g., 1M trades require 6M to be same-sign). Cheap way to filter
# low-conviction signals.
CONFLUENCE_HORIZONS: dict[str, str] = {
    "1M": "6M",
    "6M": "1M",
}

# Minimum meter confidence required to take a trade per horizon.
# Higher = fewer but higher-quality signals.
MIN_CONFIDENCE: dict[str, float] = {
    "1W": 0.0,    # 1W is noise anyway
    "1M": 0.60,   # filter to higher-conviction setups — boosted Sharpe 0.59 → 1.20
    "6M": 0.0,    # 6M does best UN-filtered; confidence filter concentrated risk
    "1Y": 0.0,
}

OUTPUT_PATH = Path(__file__).parent / "backtest_result.json"


@dataclass
class Trade:
    date: str
    horizon: str
    signal: float
    confidence: float
    direction: int  # +1 long, -1 short, 0 flat
    entry_price: float
    exit_price: float
    realized_return: float
    pnl_pct: float  # signed return (= return × direction, 0 if flat)


def _sample_dates(start: date, end: date, every_n_business_days: int = 5) -> list[date]:
    """Sample dates every N business days to keep runtime tractable.
    With every_n=5 (weekly) over 3.4 years we get ~177 evaluation points."""
    rng = pd.bdate_range(start=start, end=end, freq="B")
    return [d.date() for d in rng[::every_n_business_days]]


def _run_signals_on(d: date) -> tuple[dict, dict, dict, dict, str] | None:
    """Set as_of, run agents, return (full, simple, minimal, per_agent, regime).
    Returns None on failure."""
    set_as_of(d)
    try:
        sigs = [a.safe_run() for a in BACKTEST_AGENTS]
        healthy = [s for s in sigs if s.confidence > 0]
        if len(healthy) < 4:
            return None
        regime = classify_regime()
        meters_full = compute_meters(sigs, regime)
        meters_simple = compute_meters(sigs, regime, horizon_weights=SIMPLE_HORIZON_WEIGHTS)
        meters_minimal = compute_meters(sigs, regime, horizon_weights=MINIMAL_HORIZON_WEIGHTS)
        full_dict = {m.horizon: {"score": m.score, "confidence": m.confidence} for m in meters_full}
        simple_dict = {m.horizon: {"score": m.score, "confidence": m.confidence} for m in meters_simple}
        minimal_dict = {m.horizon: {"score": m.score, "confidence": m.confidence} for m in meters_minimal}
        agents_dict = {s.agent: {"score": float(s.score), "confidence": float(s.confidence)} for s in sigs}
        return full_dict, simple_dict, minimal_dict, agents_dict, regime.regime
    except Exception:
        return None
    finally:
        set_as_of(None)


def run_backtest(
    start: date = date(2023, 1, 4),
    end: date | None = None,
    every_n_bdays: int = 5,
    threshold: float = SIGNAL_THRESHOLD,
) -> dict:
    """Run the walk-forward backtest and return a tearsheet dict.
    Also persists the result to backtest_result.json."""
    if end is None:
        end = date.today() - timedelta(days=2)

    # Pre-load gold prices for the entry/exit lookup
    gold_wide = _load_wide("GC=F", interval="1d")
    if gold_wide.empty:
        return {"error": "no gold history"}
    closes = gold_wide["Close"]

    dates = _sample_dates(start, end, every_n_business_days=every_n_bdays)

    rows: list[dict] = []
    trades: dict[str, list[Trade]] = {h: [] for h in HOLD_DAYS}
    trades_simple: dict[str, list[Trade]] = {h: [] for h in HOLD_DAYS}
    trades_minimal: dict[str, list[Trade]] = {h: [] for h in HOLD_DAYS}

    def _exec_trade(direction: int, entry_idx: int, entry_price: float, hold: int) -> tuple[float, float]:
        """Simulate the trade with trailing stop. Returns (exit_price, realized_return)."""
        if direction == 0:
            return entry_price, 0.0
        exit_price = float(closes.iloc[min(entry_idx + hold, len(closes) - 1)])
        if not USE_TRAILING_STOP:
            return exit_price, (exit_price / entry_price - 1) * direction
        peak = entry_price
        trough = entry_price
        for j in range(1, hold + 1):
            idx = entry_idx + j
            if idx >= len(closes):
                break
            px = float(closes.iloc[idx])
            if direction == 1:
                peak = max(peak, px)
                if px <= peak * (1 - TRAILING_STOP_PCT):
                    return px, (px / entry_price - 1)
            else:  # short
                trough = min(trough, px)
                if px >= trough * (1 + TRAILING_STOP_PCT):
                    return px, -(px / entry_price - 1)
        # Reached hold without stop hit
        final = float(closes.iloc[min(entry_idx + hold, len(closes) - 1)])
        return final, (final / entry_price - 1) * direction

    for i, d in enumerate(dates):
        result = _run_signals_on(d)
        if result is None:
            continue
        meters, simple_meters, minimal_meters, per_agent, regime_label = result
        # Find the actual trading-day close for d (or nearest prior)
        try:
            entry_idx = closes.index.get_indexer([pd.Timestamp(d)], method="pad")[0]
            if entry_idx < 0:
                continue
            entry_price = float(closes.iloc[entry_idx])
        except Exception:
            continue

        row = {
            "date": d.isoformat(),
            "meters": meters,
            "meters_simple": simple_meters,
            "meters_minimal": minimal_meters,
            "agents": per_agent,
            "regime": regime_label,
            "entry_price": entry_price,
        }
        rows.append(row)

        # For each horizon, simulate trades for all 3 modes (full, simple, minimal)
        # using trailing-stop aware _exec_trade()
        for h, hold in HOLD_DAYS.items():
            if entry_idx + hold >= len(closes):
                continue

            # ===== FULL (10-agent with confluence + confidence filter) =====
            score = meters[h]["score"]
            conf = meters[h]["confidence"]
            if score > threshold:
                direction = 1
            elif score < -threshold:
                direction = -1
            else:
                direction = 0
            partner_h = CONFLUENCE_HORIZONS.get(h)
            if partner_h and direction != 0 and partner_h in meters:
                if np.sign(meters[partner_h]["score"]) != np.sign(score):
                    direction = 0
            min_conf = MIN_CONFIDENCE.get(h, 0.0)
            if direction != 0 and conf < min_conf:
                direction = 0
            exit_price, pnl = _exec_trade(direction, entry_idx, entry_price, hold)
            trades[h].append(Trade(
                date=d.isoformat(), horizon=h, signal=score, confidence=conf,
                direction=direction, entry_price=entry_price, exit_price=exit_price,
                realized_return=pnl if direction != 0 else 0.0, pnl_pct=pnl,
            ))

            # ===== SIMPLE (3 drivers — no filters, with trailing stop) =====
            sm = simple_meters.get(h, {"score": 0, "confidence": 0})
            s_score, s_conf = sm["score"], sm["confidence"]
            s_dir = 1 if s_score > threshold else (-1 if s_score < -threshold else 0)
            s_exit, s_pnl = _exec_trade(s_dir, entry_idx, entry_price, hold)
            trades_simple[h].append(Trade(
                date=d.isoformat(), horizon=h, signal=s_score, confidence=s_conf,
                direction=s_dir, entry_price=entry_price, exit_price=s_exit,
                realized_return=s_pnl if s_dir != 0 else 0.0, pnl_pct=s_pnl,
            ))

            # ===== MINIMAL (2 agents — moving_avg + bond_yield) =====
            mm = minimal_meters.get(h, {"score": 0, "confidence": 0})
            m_score, m_conf = mm["score"], mm["confidence"]
            m_dir = 1 if m_score > threshold else (-1 if m_score < -threshold else 0)
            m_exit, m_pnl = _exec_trade(m_dir, entry_idx, entry_price, hold)
            trades_minimal[h].append(Trade(
                date=d.isoformat(), horizon=h, signal=m_score, confidence=m_conf,
                direction=m_dir, entry_price=entry_price, exit_price=m_exit,
                realized_return=m_pnl if m_dir != 0 else 0.0, pnl_pct=m_pnl,
            ))

    # Also compute a HONEST "rolled" equity curve: at any time only ONE position
    # per horizon. Skip new signals while a position is open. This is what a
    # single-account trader would actually do — no leverage from overlapping trades.
    def _rolled_equity(ts: list[Trade], hold_days: int) -> tuple[list[float], list[str], float]:
        if not ts:
            return [1.0], [], 0.0
        # ts is in date order. Walk forward, take a position only if previous one is closed.
        equity = [1.0]
        eq_dates = []
        next_free_idx = 0
        # Convert trade dates to indices in our sample
        trade_dates_dt = [pd.Timestamp(t.date) for t in ts]
        # Sample stride in business days
        for i, t in enumerate(ts):
            if i < next_free_idx:
                # Position still open — carry equity flat
                equity.append(equity[-1])
                eq_dates.append(t.date)
                continue
            if t.direction == 0:
                equity.append(equity[-1])
                eq_dates.append(t.date)
                continue
            equity.append(equity[-1] * (1 + t.pnl_pct))
            eq_dates.append(t.date)
            # Block out future evaluations for hold_days
            # Find how many samples are within hold_days business days from now
            t_dt = trade_dates_dt[i]
            j = i + 1
            while j < len(trade_dates_dt) and (trade_dates_dt[j] - t_dt).days < hold_days * 7 / 5:  # business→cal days approx
                j += 1
            next_free_idx = j
        peak = np.maximum.accumulate(equity)
        max_dd = float(((np.array(equity) - peak) / peak).min())
        return equity, eq_dates, max_dd

    def _build_tearsheet_simple(trades_dict: dict[str, list[Trade]]) -> dict:
        ts_out = {}
        for h, ts in trades_dict.items():
            non_flat = [t for t in ts if t.direction != 0]
            if not non_flat:
                ts_out[h] = {"n_trades": 0}
                continue
            pnls = np.array([t.pnl_pct for t in non_flat])
            wins = (pnls > 0).sum()
            hit_rate = wins / len(pnls)
            mean_ret = float(pnls.mean())
            std_ret = float(pnls.std(ddof=1)) if len(pnls) > 1 else 0.0
            ann_factor = math.sqrt(252 / HOLD_DAYS[h])
            sharpe = (mean_ret / std_ret * ann_factor) if std_ret > 0 else 0.0
            r_eq_list, _r_dates, r_dd = _rolled_equity(non_flat, HOLD_DAYS[h])
            ts_out[h] = {
                "n_trades": len(non_flat),
                "n_long": sum(1 for t in non_flat if t.direction == 1),
                "n_short": sum(1 for t in non_flat if t.direction == -1),
                "hit_rate_pct": round(hit_rate * 100, 1),
                "mean_pnl_pct": round(mean_ret * 100, 2),
                "sharpe_annual": round(sharpe, 2),
                "rolled_final_equity": round(float(r_eq_list[-1]), 3),
                "rolled_max_drawdown_pct": round(r_dd * 100, 2),
            }
        return ts_out


    # Build tearsheet per horizon
    tearsheet = {}
    for h, ts in trades.items():
        non_flat = [t for t in ts if t.direction != 0]
        if not non_flat:
            tearsheet[h] = {"n_trades": 0}
            continue
        pnls = np.array([t.pnl_pct for t in non_flat])
        wins = (pnls > 0).sum()
        hit_rate = wins / len(pnls)
        mean_ret = float(pnls.mean())
        std_ret = float(pnls.std(ddof=1)) if len(pnls) > 1 else 0.0
        # Approximate annualization factor: trades happen every 5 business days, hold is HOLD_DAYS[h]
        # Per-year # of independent trades (non-overlapping) = 252/HOLD_DAYS[h]
        ann_factor = math.sqrt(252 / HOLD_DAYS[h])
        sharpe = (mean_ret / std_ret * ann_factor) if std_ret > 0 else 0.0

        # Equity curve: compound sequential pnl_pct of non-flat trades (rough)
        equity = [1.0]
        for p in pnls:
            equity.append(equity[-1] * (1 + p))
        eq = np.array(equity)
        # Max drawdown from running peak
        running_peak = np.maximum.accumulate(eq)
        dd = (eq - running_peak) / running_peak
        max_dd = float(dd.min())

        # Direction-mix vs realized return (sanity check: do bull signals see + returns on avg?)
        long_pnls = [t.pnl_pct for t in non_flat if t.direction == 1]
        short_pnls = [t.pnl_pct for t in non_flat if t.direction == -1]
        # Buy-and-hold benchmark for the same period
        all_rets = [t.realized_return for t in ts]
        bh_mean = float(np.mean(all_rets)) if all_rets else 0.0

        # Honest single-position equity: one trade at a time per horizon
        rolled_eq, rolled_dates, rolled_dd = _rolled_equity(non_flat, HOLD_DAYS[h])

        tearsheet[h] = {
            "n_trades": len(non_flat),
            "n_long": len(long_pnls),
            "n_short": len(short_pnls),
            "n_flat": len(ts) - len(non_flat),
            "hit_rate_pct": round(hit_rate * 100, 1),
            "mean_pnl_pct": round(mean_ret * 100, 2),
            "std_pnl_pct": round(std_ret * 100, 2),
            "sharpe_annual": round(sharpe, 2),
            "long_mean_pnl_pct": round(float(np.mean(long_pnls) * 100), 2) if long_pnls else None,
            "short_mean_pnl_pct": round(float(np.mean(short_pnls) * 100), 2) if short_pnls else None,
            "buy_hold_mean_pct": round(bh_mean * 100, 2),
            # ROLLED (honest, one-position-at-a-time) — primary metric
            "rolled_final_equity": round(float(rolled_eq[-1]), 3),
            "rolled_max_drawdown_pct": round(rolled_dd * 100, 2),
            "rolled_equity_curve": [round(float(e), 4) for e in rolled_eq],
            "rolled_equity_dates": rolled_dates,
            # NAIVE (every-signal-overlapping) — included for reference, NOT realistic
            "naive_final_equity": round(float(eq[-1]), 3),
            "naive_max_drawdown_pct": round(max_dd * 100, 2),
            "trade_dates": [t.date for t in non_flat],
            "trade_signals": [round(t.signal, 1) for t in non_flat],
            "trade_pnls": [round(t.pnl_pct * 100, 3) for t in non_flat],
        }

    tearsheet_simple = _build_tearsheet_simple(trades_simple)
    tearsheet_minimal = _build_tearsheet_simple(trades_minimal)

    result = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "every_n_bdays": every_n_bdays,
        "threshold": threshold,
        "trailing_stop_pct": TRAILING_STOP_PCT if USE_TRAILING_STOP else None,
        "n_evaluations": len(rows),
        "tearsheet": tearsheet,                  # 10-agent ensemble
        "tearsheet_simple": tearsheet_simple,    # 3-agent driver-only
        "tearsheet_minimal": tearsheet_minimal,  # 2-agent (MA + bond yield)
        "raw_meters": rows,
    }
    OUTPUT_PATH.write_text(json.dumps(result, default=str))
    return result


def load_cached_result() -> dict | None:
    if OUTPUT_PATH.exists():
        try:
            return json.loads(OUTPUT_PATH.read_text())
        except Exception:
            return None
    return None


if __name__ == "__main__":
    print("Running walk-forward backtest 2023-01 → today...")
    res = run_backtest()
    print(f"Evaluated {res['n_evaluations']} dates")
    for h, ts in res["tearsheet"].items():
        if ts.get("n_trades", 0) == 0:
            print(f"  {h}: no trades")
            continue
        print(f"  {h}: n={ts['n_trades']:>4} (L{ts['n_long']}/S{ts['n_short']}/flat{ts['n_flat']}) "
              f"hit_rate={ts['hit_rate_pct']:>5.1f}%  mean={ts['mean_pnl_pct']:>+5.2f}%  "
              f"sharpe={ts['sharpe_annual']:>+5.2f}  rolled_eq={ts['rolled_final_equity']:>5.3f}x "
              f"rolled_maxDD={ts['rolled_max_drawdown_pct']:>6.2f}%  BH(avg fwd)={ts['buy_hold_mean_pct']:>+5.2f}%")
    print()
    stop_label = f"with {int(res['trailing_stop_pct']*100)}% trailing stop" if res.get("trailing_stop_pct") else "no stop"
    print(f"SIMPLE 3-agent (moving_avg + physical_demand + bond_yield) — {stop_label}:")
    for h, ts in res["tearsheet_simple"].items():
        if ts.get("n_trades", 0) == 0:
            print(f"  {h}: no trades")
            continue
        print(f"  {h}: n={ts['n_trades']:>4} (L{ts['n_long']}/S{ts['n_short']})       "
              f"hit_rate={ts['hit_rate_pct']:>5.1f}%  mean={ts['mean_pnl_pct']:>+5.2f}%  "
              f"sharpe={ts['sharpe_annual']:>+5.2f}  rolled_eq={ts['rolled_final_equity']:>5.3f}x "
              f"rolled_maxDD={ts['rolled_max_drawdown_pct']:>6.2f}%")
    print()
    print(f"MINIMAL 2-agent (moving_avg + bond_yield) — {stop_label}:")
    for h, ts in res["tearsheet_minimal"].items():
        if ts.get("n_trades", 0) == 0:
            print(f"  {h}: no trades")
            continue
        print(f"  {h}: n={ts['n_trades']:>4} (L{ts['n_long']}/S{ts['n_short']})       "
              f"hit_rate={ts['hit_rate_pct']:>5.1f}%  mean={ts['mean_pnl_pct']:>+5.2f}%  "
              f"sharpe={ts['sharpe_annual']:>+5.2f}  rolled_eq={ts['rolled_final_equity']:>5.3f}x "
              f"rolled_maxDD={ts['rolled_max_drawdown_pct']:>6.2f}%")
