"""Declarative, validated NOVARA engine configurations."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from novara import AdaptiveDecisionEngine

@dataclass(frozen=True)
class EngineConfig:
    exploration: float = 0.8
    peer_weight: float = 0.25
    novelty_weight: float = 0.1
    cost_weight: float = 0.05

    def __post_init__(self):
        AdaptiveDecisionEngine(**asdict(self))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def key(self) -> tuple[float, float, float, float]:
        return (self.exploration, self.peer_weight, self.novelty_weight, self.cost_weight)

    def build_engine(self) -> AdaptiveDecisionEngine:
        return AdaptiveDecisionEngine(**self.to_dict())
