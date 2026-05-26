"""Per-agent solo backtest.

For each agent, run a trading strategy that uses ONLY that agent's score
(no aggregation, no other agents). Compare to the 10-agent ensemble.

The cleanest test of "is this agent doing real work, or is it noise?"
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

BACKTEST_PATH = Path(__file__).parent / "backtest_result.json"
HOLD_DAYS = {"1W": 5, "1M": 21, "6M": 126, "1Y": 252}
SIGNAL_THRESHOLD = 25


def _rolled_equity(pnls: list[float]) -> tuple[float, float]:
    """Compound non-flat trades sequentially. Returns (final_equity, max_dd)."""
    if not pnls:
        return 1.0, 0.0
    eq = [1.0]
    for p in pnls:
        eq.append(eq[-1] * (1 + p))
    eq_arr = np.array(eq)
    peak = np.maximum.accumulate(eq_arr)
    dd = (eq_arr - peak) / peak
    return float(eq_arr[-1]), float(dd.min())


def run_solo() -> dict:
    raw = json.loads(BACKTEST_PATH.read_text())
    rows = raw.get("raw_meters", [])
    if not rows or "agents" not in rows[0]:
        return {"error": "backtest must be re-run with per-agent capture"}

    gold = yf.download("GC=F", period="5y", interval="1d", progress=False, auto_adjust=False)
    if hasattr(gold.columns, "get_level_values"):
        gold.columns = gold.columns.get_level_values(0)
    gold.index = pd.to_datetime(gold.index).normalize()
    closes = gold["Close"]

    agents = list(rows[0]["agents"].keys())
    out: dict = {"agents": {}, "horizons": list(HOLD_DAYS.keys())}

    for agent_name in agents:
        per_horizon = {}
        for h, hold in HOLD_DAYS.items():
            pnls = []
            hits = 0
            n_long = n_short = n_flat = 0
            for row in rows:
                d = pd.Timestamp(row["date"])
                try:
                    entry_idx = closes.index.get_indexer([d], method="pad")[0]
                except Exception:
                    continue
                if entry_idx < 0 or entry_idx + hold >= len(closes):
                    continue
                entry = float(closes.iloc[entry_idx])
                exit_ = float(closes.iloc[entry_idx + hold])
                ret = exit_ / entry - 1
                agent_data = row["agents"].get(agent_name)
                if not agent_data or agent_data["confidence"] == 0:
                    n_flat += 1
                    continue
                score = agent_data["score"]
                if score > SIGNAL_THRESHOLD:
                    direction = 1; n_long += 1
                elif score < -SIGNAL_THRESHOLD:
                    direction = -1; n_short += 1
                else:
                    direction = 0; n_flat += 1
                if direction != 0:
                    pnl = ret * direction
                    pnls.append(pnl)
                    if pnl > 0:
                        hits += 1
            n = len(pnls)
            if n == 0:
                per_horizon[h] = {"n_trades": 0}
                continue
            arr = np.array(pnls)
            hit_rate = hits / n
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if n > 1 else 0.0
            ann_factor = math.sqrt(252 / hold)
            sharpe = (mean / std * ann_factor) if std > 0 else 0.0
            final_eq, max_dd = _rolled_equity(pnls)
            per_horizon[h] = {
                "n_trades": n,
                "n_long": n_long,
                "n_short": n_short,
                "n_flat": n_flat,
                "hit_rate_pct": round(hit_rate * 100, 1),
                "mean_pnl_pct": round(mean * 100, 2),
                "sharpe_annual": round(sharpe, 2),
                "rolled_final_equity": round(final_eq, 3),
                "rolled_max_drawdown_pct": round(max_dd * 100, 2),
            }
        out["agents"][agent_name] = per_horizon

    return out


def print_report(res: dict) -> None:
    print("=" * 90)
    print("PER-AGENT SOLO BACKTEST — each agent used alone as the only signal")
    print("=" * 90)
    print()
    # Compact table per horizon
    for h in res["horizons"]:
        print(f"\n  Horizon: {h}")
        print(f"  {'agent':<18} {'n':<5} {'L/S':<8} {'hit %':<8} {'mean %':<8} {'sharpe':<8} {'eq':<7} {'maxDD %'}")
        rows = []
        for a, hd in res["agents"].items():
            d = hd.get(h)
            if not d or d.get("n_trades", 0) < 5:
                rows.append((a, None))
                continue
            rows.append((a, d))
        # Sort by Sharpe descending
        rows.sort(key=lambda x: -(x[1]["sharpe_annual"] if x[1] else -99))
        for a, d in rows:
            if d is None:
                print(f"  {a:<18} —")
                continue
            print(f"  {a:<18} {d['n_trades']:<5} {d['n_long']}/{d['n_short']:<6} "
                  f"{d['hit_rate_pct']:<8.1f} {d['mean_pnl_pct']:<+8.2f} "
                  f"{d['sharpe_annual']:<+8.2f} {d['rolled_final_equity']:<7.3f} "
                  f"{d['rolled_max_drawdown_pct']:+.1f}")


if __name__ == "__main__":
    res = run_solo()
    if "error" in res:
        print(res["error"])
    else:
        print_report(res)
