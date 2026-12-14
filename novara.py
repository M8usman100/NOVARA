"""NOVARA: Adaptive Outcome-Guided Decision Engine.

A transparent, standard-library-only online action-ranking baseline.
Peer-relative lift is observational and is not a causal-effect estimator.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import log, sqrt
from typing import Hashable, Iterable


@dataclass(frozen=True)
class Candidate:
    action: Hashable
    predicted_reward: float
    cost: float = 0.0


@dataclass(frozen=True)
class Decision:
    action: Hashable
    score: float
    predicted_reward: float
    exploration: float
    peer_lift: float
    novelty: float
    cost_penalty: float


@dataclass
class _Stats:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    prediction_error_sum: float = 0.0
    prediction_count: int = 0

    def add(self, reward: float, prediction_error: float | None) -> None:
        self.count += 1
        delta = reward - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (reward - self.mean)
        if prediction_error is not None:
            self.prediction_error_sum += prediction_error
            self.prediction_count += 1

    @property
    def prediction_bias(self) -> float:
        if not self.prediction_count:
            return 0.0
        return self.prediction_error_sum / self.prediction_count


class AdaptiveDecisionEngine:
    """Ranks actions and learns from observed rewards.

    Rewards and predictions should use a consistent scale. The engine does not
    assume rewards are probabilities; they may be any finite numeric utility.
    """

    def __init__(
        self,
        *,
        exploration: float = 0.8,
        peer_weight: float = 0.25,
        novelty_weight: float = 0.1,
        cost_weight: float = 0.05,
    ) -> None:
        weights = (exploration, peer_weight, novelty_weight, cost_weight)
        if any(not self._finite(x) or x < 0 for x in weights):
            raise ValueError("All weights must be finite and non-negative.")
        self.exploration = exploration
        self.peer_weight = peer_weight
        self.novelty_weight = novelty_weight
        self.cost_weight = cost_weight
        self._stats: dict[tuple[Hashable, Hashable], _Stats] = {}
        self._context_trials: dict[Hashable, int] = {}

    @staticmethod
    def _finite(value: float) -> bool:
        try:
            return value == value and abs(value) != float("inf")
        except (TypeError, ValueError):
            return False

    def _get_stats(self, context: Hashable, action: Hashable) -> _Stats:
        return self._stats.setdefault((context, action), _Stats())

    def choose(
        self,
        context: Hashable,
        candidates: Iterable[Candidate],
        *,
        budget: float | None = None,
    ) -> Decision:
        items = list(candidates)
        if not items:
            raise ValueError("At least one candidate is required.")
        if budget is not None and (not self._finite(budget) or budget < 0):
            raise ValueError("Budget must be finite and non-negative.")

        seen: set[Hashable] = set()
        for item in items:
            try:
                duplicate = item.action in seen
                seen.add(item.action)
            except TypeError as exc:
                raise TypeError("Candidate actions must be hashable.") from exc
            if duplicate:
                raise ValueError("Candidate actions must be unique per decision.")
            if not self._finite(item.predicted_reward) or not self._finite(item.cost):
                raise ValueError("Predictions and costs must be finite.")
            if item.cost < 0:
                raise ValueError("Candidate cost cannot be negative.")

        feasible = [x for x in items if budget is None or x.cost <= budget]
        if not feasible:
            raise ValueError("No candidate fits the supplied budget.")

        total = self._context_trials.get(context, 0)
        peer_stats = [
            self._get_stats(context, x.action)
            for x in feasible
            if self._get_stats(context, x.action).count
        ]
        peer_mean = (
            sum(s.mean for s in peer_stats) / len(peer_stats)
            if peer_stats else None
        )

        ranked: list[Decision] = []
        for item in feasible:
            stats = self._get_stats(context, item.action)
            calibrated = item.predicted_reward + stats.prediction_bias
            explore = self.exploration * sqrt(log(1 + total) / (1 + stats.count))
            peer_lift = (
                stats.mean - peer_mean
                if stats.count and peer_mean is not None and len(peer_stats) > 1
                else 0.0
            )
            novelty = 1.0 / sqrt(1 + stats.count)
            penalty = self.cost_weight * item.cost
            score = (
                calibrated + explore + self.peer_weight * peer_lift
                + self.novelty_weight * novelty - penalty
            )
            ranked.append(Decision(
                action=item.action,
                score=score,
                predicted_reward=calibrated,
                exploration=explore,
                peer_lift=peer_lift,
                novelty=novelty,
                cost_penalty=penalty,
            ))

        # Python's stable max preserves input order on exact ties.
        return max(ranked, key=lambda result: result.score)

    def observe(
        self,
        context: Hashable,
        action: Hashable,
        reward: float,
        *,
        predicted_reward: float | None = None,
    ) -> None:
        if not self._finite(reward):
            raise ValueError("Reward must be finite.")
        if predicted_reward is not None and not self._finite(predicted_reward):
            raise ValueError("Predicted reward must be finite.")
        error = reward - predicted_reward if predicted_reward is not None else None
        self._get_stats(context, action).add(reward, error)
        self._context_trials[context] = self._context_trials.get(context, 0) + 1

    def report(self, context: Hashable, action: Hashable) -> dict[str, float | int]:
        """Return a read-only summary of the stored statistics."""
        stats = self._get_stats(context, action)
        variance = stats.m2 / (stats.count - 1) if stats.count > 1 else 0.0
        return {
            "count": stats.count,
            "mean_reward": stats.mean,
            "sample_variance": variance,
            "prediction_bias": stats.prediction_bias,
        }
