"""Validate TopSignalDetector against ALL historical gold tops.

A "top" is defined rigorously:
  - Local maximum: highest close in a ±20-day window
  - Followed by drop ≥ 5% within next 60 days
  - At least 30 days since previous top (don't double-count)

For each top T, check: did detector fire on any day in [T - 14d, T] ?
  - YES → caught
  - NO  → missed

For each detector fire F on a non-top day, count as false positive IF
  no top occurred in [F, F + 30d].

Reports:
  - Recall: caught_tops / total_tops
  - Precision: true_fires / total_fires
  - Average lead time when caught (how many days BEFORE the top)
"""
from __future__ import annotations

import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from agents.data import set_as_of, _load_wide
from top_signal import detect_top


def find_tops(closes: pd.Series, window: int = 20, drop_threshold: float = 0.05,
              min_spacing_days: int = 30, follow_through_days: int = 60) -> list[tuple[pd.Timestamp, float]]:
    """Find all significant local tops."""
    if len(closes) < window * 2 + follow_through_days:
        return []
    tops: list[tuple[pd.Timestamp, float]] = []
    for i in range(window, len(closes) - follow_through_days):
        local_close = closes.iloc[i]
        # Local max check
        if local_close != closes.iloc[i - window:i + window + 1].max():
            continue
        # Drop check
        future = closes.iloc[i:i + follow_through_days + 1]
        if future.min() / local_close - 1 >= -drop_threshold:
            continue
        d = closes.index[i]
        # Spacing
        if tops and (d - tops[-1][0]).days < min_spacing_days:
            # Replace if higher
            if local_close > tops[-1][1]:
                tops[-1] = (d, float(local_close))
            continue
        tops.append((d, float(local_close)))
    return tops


def run_detector_history(start_date: pd.Timestamp, end_date: pd.Timestamp,
                          threshold: int, every_n_days: int = 1) -> dict[pd.Timestamp, dict]:
    """Run detector on every Nth business day, return {date: signal_dict}."""
    out: dict[pd.Timestamp, dict] = {}
    cur = start_date
    cnt = 0
    while cur <= end_date:
        if cur.weekday() < 5:  # weekdays only
            cnt += 1
            if cnt % every_n_days == 0:
                try:
                    set_as_of(cur.date())
                    sig = detect_top(threshold=threshold)
                    out[cur] = {
                        "fired": sig.fired,
                        "n_conditions_true": sig.n_conditions_true,
                        "reasons": sig.reasons,
                    }
                except Exception:
                    pass
                finally:
                    set_as_of(None)
        cur = cur + pd.Timedelta(days=1)
    return out


def main(threshold: int = 3, lookback_window: int = 14, future_no_top_window: int = 30,
          rally_only: bool = False, min_prior_rally_pct: float = 15.0):
    print(f"=" * 75)
    print(f"TopSignalDetector validation — threshold ≥ {threshold} of 6 conditions")
    print(f"=" * 75)

    # Load 5 years of gold daily
    gold = yf.download("GC=F", period="5y", interval="1d", progress=False, auto_adjust=False)
    if hasattr(gold.columns, "get_level_values"):
        gold.columns = gold.columns.get_level_values(0)
    gold.index = pd.to_datetime(gold.index).normalize()
    closes = gold["Close"]
    print(f"\nLoaded gold prices: {closes.index[0].date()} → {closes.index[-1].date()} ({len(closes)} bars)")

    # Find tops
    tops_all = find_tops(closes)
    if rally_only:
        # Filter to tops preceded by a meaningful rally (>min_prior_rally_pct over 90d)
        tops = []
        for t, px in tops_all:
            past = closes.loc[:t]
            if len(past) >= 90:
                rally = (px / float(past.iloc[-90]) - 1) * 100
                if rally >= min_prior_rally_pct:
                    tops.append((t, px))
        print(f"\nFiltered to {len(tops)}/{len(tops_all)} TRENDING-MARKET tops (rally >{min_prior_rally_pct}% in prior 90d):")
    else:
        tops = tops_all
        print(f"\nIdentified {len(tops)} significant tops (≥5% drop in 60 days):")
    for t, px in tops:
        # Next-60d drawdown depth
        future = closes.loc[t:t + pd.Timedelta(days=90)]
        if len(future) > 1:
            dd = (future.min() / px - 1) * 100
            print(f"  {t.date()}  ${px:.0f}  → max drop next 60d: {dd:+.1f}%")

    # Run detector on every business day (slow but worth it)
    print(f"\nRunning detector daily from {closes.index[200].date()} ...")
    sigs = run_detector_history(closes.index[200], closes.index[-1], threshold=threshold, every_n_days=1)
    fire_dates = [d for d, s in sigs.items() if s["fired"]]
    print(f"  Detector evaluated on {len(sigs)} days; fired on {len(fire_dates)} days.")

    # Group consecutive fire days into "fire events"
    fire_events: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if fire_dates:
        sorted_fires = sorted(fire_dates)
        cur_start = sorted_fires[0]
        cur_end = sorted_fires[0]
        for d in sorted_fires[1:]:
            if (d - cur_end).days <= 7:
                cur_end = d
            else:
                fire_events.append((cur_start, cur_end))
                cur_start = d
                cur_end = d
        fire_events.append((cur_start, cur_end))

    # Match tops to detector fires
    caught = []
    missed = []
    for t, px in tops:
        window_start = t - pd.Timedelta(days=lookback_window)
        # Did detector fire in [t - lookback, t]?
        fires_in_window = [d for d in fire_dates if window_start <= d <= t]
        if fires_in_window:
            first_fire = min(fires_in_window)
            lead_days = (t - first_fire).days
            caught.append((t, px, first_fire, lead_days))
        else:
            missed.append((t, px))

    recall = len(caught) / len(tops) if tops else 0

    # False positives: fire events with no top in next 30d
    false_positives = 0
    true_fire_events = 0
    for fe_start, fe_end in fire_events:
        # Was there a top within [fe_start, fe_start + 30d]?
        match = any(fe_start <= t <= fe_start + pd.Timedelta(days=future_no_top_window) for t, _ in tops)
        if match:
            true_fire_events += 1
        else:
            false_positives += 1
    n_fire_events = len(fire_events)
    precision = true_fire_events / n_fire_events if n_fire_events else 0

    print(f"\n{'-' * 75}")
    print(f"RESULTS — threshold = {threshold}")
    print(f"{'-' * 75}")
    print(f"  Total significant tops:  {len(tops)}")
    print(f"  Caught (signal fired ≤{lookback_window}d before): {len(caught)}")
    print(f"  Missed:                  {len(missed)}")
    print(f"  Recall:                  {recall*100:.1f}%")
    print()
    print(f"  Detector fire events:    {n_fire_events}")
    print(f"  True fires (top within {future_no_top_window}d): {true_fire_events}")
    print(f"  False positives:         {false_positives}")
    print(f"  Precision:               {precision*100:.1f}%")
    if caught:
        leads = [c[3] for c in caught]
        print(f"  Avg lead time:           {np.mean(leads):.1f} days before top")
    print()
    if caught:
        print("Tops caught:")
        for t, px, fire, lead in caught:
            print(f"  ✓ {t.date()} (${px:.0f})  ← first fired {fire.date()} ({lead}d lead)")
    if missed:
        print()
        print("Tops MISSED:")
        for t, px in missed:
            print(f"  ✗ {t.date()} (${px:.0f})")

    return {"recall": recall, "precision": precision, "n_tops": len(tops), "threshold": threshold}


if __name__ == "__main__":
    print("\n" + "#" * 75)
    print("# PHASE 1 — ALL tops (chop + trending)")
    print("#" * 75)
    results_all = []
    for thr in [2, 3, 4]:
        r = main(threshold=thr, rally_only=False)
        results_all.append(r)
        print()
    print("=" * 75)
    print("ALL tops summary:")
    print(f"  {'threshold':<12} {'recall':<10} {'precision':<12} {'n_tops':<8}")
    for r in results_all:
        print(f"  {r['threshold']:<12} {r['recall']*100:>5.1f}%    {r['precision']*100:>5.1f}%      {r['n_tops']}")

    print("\n" + "#" * 75)
    print("# PHASE 2 — TRENDING-MARKET tops only (rally ≥15% in prior 90d)")
    print("# These are the 'real' blow-off tops the user wants warning of")
    print("#" * 75)
    results_trending = []
    for thr in [2, 3, 4]:
        r = main(threshold=thr, rally_only=True, lookback_window=21)
        results_trending.append(r)
        print()
    print("=" * 75)
    print("TRENDING-MARKET tops summary (lookback 21d):")
    print(f"  {'threshold':<12} {'recall':<10} {'precision':<12} {'n_tops':<8}")
    for r in results_trending:
        print(f"  {r['threshold']:<12} {r['recall']*100:>5.1f}%    {r['precision']*100:>5.1f}%      {r['n_tops']}")
