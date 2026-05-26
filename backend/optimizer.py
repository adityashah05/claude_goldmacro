"""Empirical weight optimizer.

Uses backtest_result.json to compute, per (horizon × agent), the Spearman
rank correlation between the agent's score and the realized forward return.
That correlation is *what we'd want the brain to weight by* — if an agent's
score reliably moves with what gold does next, its weight should be high.

Two-stage:
  1. TRAIN window (first 2 years of evaluations) → fit weights from correlation
  2. TEST window (remaining) → evaluate honest out-of-sample performance

We zero out negative correlations (anti-predictive agents get 0 weight, not
inverted weight — that would be data-mining the noise) and normalize.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest import HOLD_DAYS

BACKTEST_PATH = Path(__file__).parent / "backtest_result.json"


def _rank_corr(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation (no scipy dep)."""
    if len(x) < 8:
        return 0.0
    a = pd.Series(x).rank().to_numpy()
    b = pd.Series(y).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _build_fwd_returns(closes: pd.Series, dates: list[str]) -> dict[str, list[float | None]]:
    """For each horizon, return the forward return per evaluation date (None if not yet observable)."""
    fwd = {h: [] for h in HOLD_DAYS}
    for ds in dates:
        d = pd.Timestamp(ds)
        try:
            entry_idx = closes.index.get_indexer([d], method="pad")[0]
        except Exception:
            entry_idx = -1
        if entry_idx < 0:
            for h in HOLD_DAYS:
                fwd[h].append(None)
            continue
        entry = float(closes.iloc[entry_idx])
        for h, days in HOLD_DAYS.items():
            if entry_idx + days >= len(closes):
                fwd[h].append(None)
            else:
                fwd[h].append(float(closes.iloc[entry_idx + days]) / entry - 1)
    return fwd


def optimize(train_frac: float = 0.6) -> dict[str, Any]:
    """Compute correlations from training window, return suggested weights."""
    raw = json.loads(BACKTEST_PATH.read_text())
    rows = raw.get("raw_meters", [])
    if not rows or "agents" not in rows[0]:
        return {"error": "backtest must be re-run to capture per-agent scores"}

    # Load gold prices for forward returns
    import yfinance as yf
    gold = yf.download("GC=F", period="5y", interval="1d", progress=False, auto_adjust=False)
    if hasattr(gold.columns, "get_level_values"):
        gold.columns = gold.columns.get_level_values(0)
    gold.index = pd.to_datetime(gold.index).normalize()
    closes = gold["Close"]

    dates = [r["date"] for r in rows]
    fwd = _build_fwd_returns(closes, dates)

    # Train/test split
    n = len(rows)
    cut = int(n * train_frac)
    train_idx = list(range(0, cut))
    test_idx = list(range(cut, n))

    # All agent names
    agents = list(rows[0]["agents"].keys())

    # Per-(horizon, agent) correlation on train
    correlations: dict[str, dict[str, float]] = {h: {} for h in HOLD_DAYS}
    train_n: dict[str, int] = {}
    for h in HOLD_DAYS:
        valid = [i for i in train_idx if fwd[h][i] is not None]
        train_n[h] = len(valid)
        if not valid:
            for a in agents:
                correlations[h][a] = 0.0
            continue
        ret = [fwd[h][i] for i in valid]
        for a in agents:
            scores = [rows[i]["agents"][a]["score"] for i in valid]
            correlations[h][a] = round(_rank_corr(scores, ret), 4)

    # Build suggested weights: positive correlations only, normalize to sum to 1.
    # Small floor on weights to keep diversification (no single agent > 0.5).
    suggested_weights: dict[str, dict[str, float]] = {h: {} for h in HOLD_DAYS}
    for h in HOLD_DAYS:
        raw_w = {a: max(0.0, c) for a, c in correlations[h].items()}
        # Apply mild power to amplify strong correlations
        raw_w = {a: w ** 1.5 for a, w in raw_w.items()}
        total = sum(raw_w.values()) or 1.0
        norm = {a: round(w / total, 4) for a, w in raw_w.items()}
        # Cap any single agent at 0.45, redistribute
        capped = {}
        excess = 0.0
        for a, w in norm.items():
            if w > 0.45:
                excess += w - 0.45
                capped[a] = 0.45
            else:
                capped[a] = w
        # Redistribute excess proportionally
        if excess > 0:
            sub_total = sum(w for a, w in capped.items() if w < 0.45) or 1.0
            for a in list(capped.keys()):
                if capped[a] < 0.45:
                    capped[a] = round(capped[a] + excess * capped[a] / sub_total, 4)
        suggested_weights[h] = capped

    # Evaluate on test set: predict signal via the suggested weights, measure correlation
    # between predicted signal and forward return.
    eval_metrics: dict[str, dict[str, float]] = {}
    for h in HOLD_DAYS:
        valid = [i for i in test_idx if fwd[h][i] is not None]
        if not valid:
            eval_metrics[h] = {"test_n": 0}
            continue
        ret = [fwd[h][i] for i in valid]
        # New (optimized) signal:
        new_sig = []
        for i in valid:
            s = sum(suggested_weights[h].get(a, 0.0) * rows[i]["agents"][a]["score"]
                    for a in agents)
            new_sig.append(s)
        # Old (current) signal: use the meters scores from the backtest
        old_sig = [rows[i]["meters"][h]["score"] for i in valid]

        corr_new = _rank_corr(new_sig, ret)
        corr_old = _rank_corr(old_sig, ret)
        hit_old = float(np.mean([
            1 if (np.sign(s) == np.sign(r) and abs(s) > 25) else
            0 if abs(s) > 25 else None
            for s, r in zip(old_sig, ret) if abs(s) > 25
        ])) if any(abs(s) > 25 for s in old_sig) else None
        hit_new = float(np.mean([
            1 if (np.sign(s) == np.sign(r) and abs(s) > 25) else
            0 if abs(s) > 25 else None
            for s, r in zip(new_sig, ret) if abs(s) > 25
        ])) if any(abs(s) > 25 for s in new_sig) else None

        eval_metrics[h] = {
            "test_n": len(valid),
            "corr_old": round(corr_old, 3),
            "corr_new": round(corr_new, 3),
            "delta_corr": round(corr_new - corr_old, 3),
            "hit_rate_old_pct": round(hit_old * 100, 1) if hit_old is not None else None,
            "hit_rate_new_pct": round(hit_new * 100, 1) if hit_new is not None else None,
        }

    return {
        "train_n": train_n,
        "agents": agents,
        "correlations_train": correlations,
        "suggested_weights": suggested_weights,
        "test_evaluation": eval_metrics,
        "split_idx": cut,
    }


if __name__ == "__main__":
    import sys
    res = optimize()
    if "error" in res:
        print(res["error"])
        sys.exit(1)
    print("=" * 70)
    print("EMPIRICAL WEIGHT OPTIMIZER — correlations from backtest")
    print("=" * 70)
    print()
    print("Train sample sizes:", res["train_n"])
    print()
    print("Correlations (rank-corr, agent vs forward return) — TRAIN set:")
    print(f"{'agent':<18}", end="")
    for h in HOLD_DAYS:
        print(f"{h:>10}", end="")
    print()
    for a in res["agents"]:
        print(f"{a:<18}", end="")
        for h in HOLD_DAYS:
            c = res["correlations_train"][h][a]
            marker = "*" if c > 0.15 else " "
            print(f"{c:+9.3f}{marker}", end="")
        print()
    print()
    print("Suggested weights (positive correlations only, normalized):")
    print(f"{'agent':<18}", end="")
    for h in HOLD_DAYS:
        print(f"{h:>10}", end="")
    print()
    for a in res["agents"]:
        print(f"{a:<18}", end="")
        for h in HOLD_DAYS:
            w = res["suggested_weights"][h].get(a, 0)
            print(f"{w:>10.3f}", end="")
        print()
    print()
    print("Out-of-sample evaluation (TEST set, weights frozen):")
    print(f"{'horizon':<8} {'n':<5} {'corr_old':<10} {'corr_new':<10} {'Δ':<8} {'hit% old':<10} {'hit% new'}")
    for h, m in res["test_evaluation"].items():
        if m.get("test_n", 0) == 0:
            print(f"  {h}: no test data")
            continue
        ho = m.get('hit_rate_old_pct')
        hn = m.get('hit_rate_new_pct')
        print(f"{h:<8} {m['test_n']:<5} {m['corr_old']:<+10.3f} {m['corr_new']:<+10.3f} "
              f"{m['delta_corr']:<+8.3f} {ho if ho is not None else '—':<10} {hn if hn is not None else '—'}")
