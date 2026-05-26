"""Main brain — combines agent signals into 1W / 1M / 1Y meters."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from agents.base import AgentSignal
from .regime import RegimeResult, REGIME_WEIGHTS


# Horizon weight matrix: how much each agent matters per horizon.
# Rows are normalized at compute time so these are relative importance.
# SIMPLIFIED 3-agent strategy — drivers proven by per-agent solo backtest
# (1M solo Sharpe: moving_avg +1.22, physical_demand +0.95, bond_yield +0.45).
# All other agents become "context only" — visible in the UI but excluded from meters.
SIMPLE_AGENTS = {"moving_avg", "physical_demand", "bond_yield"}

SIMPLE_HORIZON_WEIGHTS: dict[str, dict[str, float]] = {
    "1W": {"moving_avg": 0.50, "physical_demand": 0.25, "bond_yield": 0.25},
    "1M": {"moving_avg": 0.45, "physical_demand": 0.30, "bond_yield": 0.25},
    "6M": {"moving_avg": 0.45, "physical_demand": 0.30, "bond_yield": 0.25},
    "1Y": {"moving_avg": 0.40, "physical_demand": 0.35, "bond_yield": 0.25},
}

# 2-agent MINIMAL strategy — purest trend + macro (no flow proxy).
# Classical CTA + macro analog: trend + real-rates equivalent.
MINIMAL_AGENTS = {"moving_avg", "bond_yield"}
MINIMAL_HORIZON_WEIGHTS: dict[str, dict[str, float]] = {
    "1W": {"moving_avg": 0.70, "bond_yield": 0.30},
    "1M": {"moving_avg": 0.65, "bond_yield": 0.35},
    "6M": {"moving_avg": 0.60, "bond_yield": 0.40},
    "1Y": {"moving_avg": 0.55, "bond_yield": 0.45},
}


HORIZON_WEIGHTS: dict[str, dict[str, float]] = {
    "1W": {
        "intraday": 0.22, "technical": 0.17, "moving_avg": 0.08, "rates": 0.07,
        "cftc": 0.04, "equity_corr": 0.14, "bond_yield": 0.05,
        "physical_demand": 0.04, "geopolitics": 0.08, "top_bottom": 0.11,
    },
    # 1M reverted to original — empirical optimizer suggestions overfit and degraded
    # out-of-sample performance. Hand-picked weights here gave the best result
    # (1.477x rolled equity, 57.6% hit rate, Sharpe 0.59).
    "1M": {
        "intraday": 0.02, "technical": 0.09, "moving_avg": 0.19, "rates": 0.19,
        "cftc": 0.14, "equity_corr": 0.04, "bond_yield": 0.14,
        "physical_demand": 0.08, "geopolitics": 0.04, "top_bottom": 0.07,
    },
    # 6M tuned: top_bottom up (modest positive corr), CFTC down (most negative).
    "6M": {
        "intraday": 0.01, "technical": 0.04, "moving_avg": 0.14, "rates": 0.16,
        "cftc": 0.06, "equity_corr": 0.04, "bond_yield": 0.14,
        "physical_demand": 0.18, "geopolitics": 0.05, "top_bottom": 0.18,
    },
    "1Y": {
        "intraday": 0.0, "technical": 0.02, "moving_avg": 0.19, "rates": 0.20,
        "cftc": 0.05, "equity_corr": 0.03, "bond_yield": 0.20,
        "physical_demand": 0.24, "geopolitics": 0.04, "top_bottom": 0.03,
    },
}


@dataclass
class HorizonMeter:
    horizon: str
    score: float          # -100..+100
    label: str            # STRONG SELL .. STRONG BUY
    confidence: float
    contributions: dict   # agent -> weighted contribution


def _label(score: float) -> str:
    if score >= 60:  return "STRONG BUY"
    if score >= 25:  return "BUY"
    if score >= -25: return "NEUTRAL"
    if score >= -60: return "SELL"
    return "STRONG SELL"


def compute_meters(signals: list[AgentSignal], regime: RegimeResult,
                    horizon_weights: dict[str, dict[str, float]] | None = None) -> list[HorizonMeter]:
    """Compute the 4 horizon meters.
    horizon_weights: pass SIMPLE_HORIZON_WEIGHTS for simplified 3-agent mode.
                     Defaults to the full HORIZON_WEIGHTS (10 agents)."""
    by_agent = {s.agent: s for s in signals}
    regime_w = REGIME_WEIGHTS.get(regime.regime, {})
    meters: list[HorizonMeter] = []
    weights_table = horizon_weights or HORIZON_WEIGHTS

    for horizon, base_weights in weights_table.items():
        contribs: dict[str, float] = {}
        weighted_sum = 0.0
        weight_total = 0.0
        conf_weighted = 0.0
        # Track confidence-weight separately so we can exclude "no-opinion" agents
        # (conf < 0.30) from the meter confidence average. They shouldn't drag the
        # meter confidence down with their abstention.
        conf_weight_total = 0.0
        for agent_name, base_w in base_weights.items():
            sig = by_agent.get(agent_name)
            if not sig or sig.confidence == 0:
                continue
            w = base_w * regime_w.get(agent_name, 1.0) * sig.confidence
            contrib = sig.score * w
            contribs[agent_name] = round(contrib, 2)
            weighted_sum += contrib
            weight_total += w
            # Only "opinionated" agents (conf ≥ 0.3) count toward meter confidence
            if sig.confidence >= 0.30:
                conf_weighted += sig.confidence * base_w
                conf_weight_total += base_w

        score = (weighted_sum / weight_total) if weight_total > 0 else 0.0
        score = float(np.clip(score, -100, 100))
        base_conf = float(np.clip(conf_weighted / conf_weight_total, 0, 1)) if conf_weight_total > 0 else 0.0

        # CONSENSUS BOOST. Independent agents agreeing on direction is more
        # confidence-inducing than any single one being right. We count agents
        # with a meaningful signal (|score| ≥ 10 AND conf ≥ 0.3 — filters out the
        # quiet agents like top_bottom in NORMAL state) and check how many agree
        # with the meter's direction.
        meaningful = [s for s in signals
                      if abs(s.score) >= 10 and s.confidence >= 0.3
                      and s.agent in base_weights]
        if meaningful and abs(score) > 5:
            aligned = sum(1 for s in meaningful if np.sign(s.score) == np.sign(score))
            consensus = aligned / len(meaningful)  # 0 to 1
            # Above 50% = directional agreement. Boost up to 1.5x when 100%.
            boost = 1.0 + 1.0 * max(0.0, consensus - 0.5)
            confidence = float(np.clip(base_conf * boost, 0.0, 0.97))
        else:
            confidence = base_conf

        meters.append(HorizonMeter(
            horizon=horizon,
            score=round(score, 1),
            label=_label(score),
            confidence=round(confidence, 2),
            contributions=contribs,
        ))
    return meters


def _agent_horizon_table(signals: list[AgentSignal], regime: RegimeResult) -> dict[str, dict[str, float]]:
    """For each agent, return its weighted contribution to each horizon."""
    regime_w = REGIME_WEIGHTS.get(regime.regime, {})
    out: dict[str, dict[str, float]] = {}
    for sig in signals:
        out[sig.agent] = {}
        for horizon, base_weights in HORIZON_WEIGHTS.items():
            base_w = base_weights.get(sig.agent, 0.0)
            w = base_w * regime_w.get(sig.agent, 1.0) * sig.confidence
            out[sig.agent][horizon] = round(sig.score * w, 2)
    return out


def build_payload(signals: list[AgentSignal], regime: RegimeResult) -> dict:
    meters_full = compute_meters(signals, regime)
    meters_simple = compute_meters(signals, regime, horizon_weights=SIMPLE_HORIZON_WEIGHTS)
    meters_minimal = compute_meters(signals, regime, horizon_weights=MINIMAL_HORIZON_WEIGHTS)
    horizon_table = _agent_horizon_table(signals, regime)
    agents_out = []
    for s in signals:
        d = s.to_dict()
        d["horizon_contributions"] = horizon_table.get(s.agent, {})
        d["is_driver"] = s.agent in SIMPLE_AGENTS
        d["is_minimal"] = s.agent in MINIMAL_AGENTS
        agents_out.append(d)
    return {
        "regime": {
            "regime": regime.regime,
            "confidence": regime.confidence,
            "rationale": regime.rationale,
            "metrics": regime.metrics,
        },
        "meters": [asdict(m) for m in meters_full],            # 10-agent ensemble
        "meters_simple": [asdict(m) for m in meters_simple],   # 3-agent proven drivers (RECOMMENDED)
        "meters_minimal": [asdict(m) for m in meters_minimal], # 2-agent (MA + bond yield)
        "simple_agents": sorted(SIMPLE_AGENTS),
        "minimal_agents": sorted(MINIMAL_AGENTS),
        "agents": agents_out,
    }
