from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any


@dataclass
class AgentSignal:
    """Standard output contract every agent must produce.

    score: -100 (max bearish) to +100 (max bullish)
    confidence: 0 to 1 — how sure the agent is in this read
    horizon: which time horizon this signal best applies to
    """

    agent: str
    score: float
    confidence: float
    horizon: str  # "1W" | "1M" | "1Y"
    rationale: str
    metrics: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent(ABC):
    name: str = "base"
    primary_horizon: str = "1W"

    @abstractmethod
    def run(self) -> AgentSignal:
        ...

    def safe_run(self) -> AgentSignal:
        try:
            return self.run()
        except Exception as e:
            return AgentSignal(
                agent=self.name,
                score=0.0,
                confidence=0.0,
                horizon=self.primary_horizon,
                rationale=f"agent failed: {type(e).__name__}: {e}",
                metrics={"error": True},
            )
