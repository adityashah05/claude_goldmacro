"""Append-only JSONL history of every snapshot.

Each line: {"t": iso, "agents": {name: {score, conf}}, "meters": {h: score}, "regime": str}.
Used by /api/history for sparklines. Trims to last MAX_LINES on read to keep things bounded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from datetime import datetime, timezone

HIST_PATH = Path(__file__).parent / "history.jsonl"
MAX_LINES = 5000  # ≈ 3.5 trading days at 1-min refresh


def append_snapshot(payload: dict) -> None:
    line = {
        "t": datetime.now(timezone.utc).isoformat(),
        "regime": payload["regime"]["regime"],
        "agents": {
            a["agent"]: {"score": a["score"], "confidence": a["confidence"]}
            for a in payload["agents"]
        },
        "meters": {m["horizon"]: m["score"] for m in payload["meters"]},
    }
    with HIST_PATH.open("a") as f:
        f.write(json.dumps(line) + "\n")
    # Periodic trim
    if HIST_PATH.stat().st_size > 5_000_000:
        _trim()


def _trim() -> None:
    lines = HIST_PATH.read_text().splitlines()[-MAX_LINES:]
    HIST_PATH.write_text("\n".join(lines) + "\n")


def read_history(limit: int = 120) -> list[dict]:
    """Return last `limit` snapshots (oldest first)."""
    if not HIST_PATH.exists():
        return []
    lines = HIST_PATH.read_text().splitlines()
    out = []
    for ln in lines[-limit:]:
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    return out
