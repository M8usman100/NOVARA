"""NOVARA: Adaptive Outcome-Guided Decision Engine.

A transparent, standard-library-only online action-ranking baseline.
Peer-relative lift is observational and is not a causal-effect estimator.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
import random
from numbers import Real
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

    @property
    def prediction_bias(self) -> float:
        if not self.prediction_count:
            return 0.0
        return self.prediction_error_sum / self.prediction_count

    def add(self, reward: float, prediction_error: float | None) -> None:
        # Calculate first so an overflow cannot leave partially-mutated state.
        count = self.count + 1
        delta = reward - self.mean
        mean = self.mean + delta / count
        m2 = self.m2 + delta * (reward - mean)
        error_sum = self.prediction_error_sum
        prediction_count = self.prediction_count
        if prediction_error is not None:
            error_sum += prediction_error
            prediction_count += 1
        if not all(isfinite(x) for x in (mean, m2, error_sum)):
            raise ValueError("Observation would overflow the running statistics.")
        self.count = count
        self.mean = mean
        self.m2 = m2
        self.prediction_error_sum = error_sum
        self.prediction_count = prediction_count


class AdaptiveDecisionEngine:
    """Ranks actions and learns from observed rewards.

    Rewards and predictions must use a consistent numeric scale. Rewards may
    be any finite real utility; they are not assumed to be probabilities.
    """

    def __init__(
        self,
        *,
        exploration: float = 0.8,
        peer_weight: float = 0.25,
        novelty_weight: float = 0.1,
        cost_weight: float = 0.05,
    ) -> None:
        self.exploration = self._number(exploration, "exploration")
        self.peer_weight = self._number(peer_weight, "peer_weight")
        self.novelty_weight = self._number(novelty_weight, "novelty_weight")
        self.cost_weight = self._number(cost_weight, "cost_weight")
        if min(self.exploration, self.peer_weight,
               self.novelty_weight, self.cost_weight) < 0:
            raise ValueError("All weights must be non-negative.")
        self._stats: dict[tuple[Hashable, Hashable], _Stats] = {}
        self._context_trials: dict[Hashable, int] = {}

    @staticmethod
    def _number(value: Real, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number, not {type(value).__name__}.")
        try:
            result = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite.") from exc
        if not isfinite(result):
            raise ValueError(f"{name} must be finite.")
        return result

    @staticmethod
    def _hashable(value: Hashable, name: str) -> None:
        try:
            hash(value)
        except TypeError as exc:
            raise TypeError(f"{name} must be hashable.") from exc

    def _get_stats(self, context: Hashable, action: Hashable) -> _Stats:
        return self._stats.setdefault((context, action), _Stats())

    def choose(
        self,
        context: Hashable,
        candidates: Iterable[Candidate],
        *,
        budget: float | None = None,
    ) -> Decision:
        self._hashable(context, "context")
        if budget is not None:
            budget = self._number(budget, "budget")
            if budget < 0:
                raise ValueError("budget must be non-negative.")

        try:
            items = list(candidates)
        except TypeError as exc:
            raise TypeError("candidates must be an iterable of Candidate objects.") from exc
        if not items:
            raise ValueError("At least one candidate is required.")

        seen: set[Hashable] = set()
        for item in items:
            if not isinstance(item, Candidate):
                raise TypeError("Every candidate must be a Candidate instance.")
            self._hashable(item.action, "candidate action")
            if item.action in seen:
                raise ValueError("Candidate actions must be unique per decision.")
            seen.add(item.action)
            self._number(item.predicted_reward, "predicted_reward")
            cost = self._number(item.cost, "cost")
            if cost < 0:
                raise ValueError("Candidate cost cannot be negative.")

        feasible = [
            item for item in items
            if budget is None or float(item.cost) <= budget
        ]
        if not feasible:
            raise ValueError("No candidate fits the supplied budget.")

        total = self._context_trials.get(context, 0)
        peer_means = [
            stats.mean for item in feasible
            if (stats := self._stats.get((context, item.action), _Stats())).count
        ]
        peer_total = sum(peer_means)
        peer_count = len(peer_means)

        ranked: list[Decision] = []
        for item in feasible:
            stats = self._stats.get((context, item.action), _Stats())
            calibrated = float(item.predicted_reward) + stats.prediction_bias
            explore = self.exploration * sqrt(log(1 + total) / (1 + stats.count))
            peer_mean = (
                (peer_total - stats.mean) / (peer_count - 1)
                if stats.count and peer_count > 1
                else None
            )
            peer_lift = (
                stats.mean - peer_mean if peer_mean is not None else 0.0
            )
            novelty = 1.0 / sqrt(1 + stats.count)
            penalty = self.cost_weight * float(item.cost)
            score = (
                calibrated + explore + self.peer_weight * peer_lift
                + self.novelty_weight * novelty - penalty
            )
            if not all(isfinite(x) for x in (calibrated, explore, peer_lift, penalty, score)):
                raise ValueError("Candidate values produce a non-finite decision score.")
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
        self._hashable(context, "context")
        self._hashable(action, "action")
        reward = self._number(reward, "reward")
        if predicted_reward is not None:
            predicted_reward = self._number(predicted_reward, "predicted_reward")
            prediction_error = reward - predicted_reward
            if not isfinite(prediction_error):
                raise ValueError("Prediction error must be finite.")
        else:
            prediction_error = None

        # Commit a new pair only after its update has passed all overflow checks.
        key = (context, action)
        stats = self._stats.get(key)
        if stats is None:
            stats = _Stats()
            stats.add(reward, prediction_error)
            self._stats[key] = stats
        else:
            stats.add(reward, prediction_error)
        self._context_trials[context] = self._context_trials.get(context, 0) + 1

    def report(self, context: Hashable, action: Hashable) -> dict[str, float | int]:
        """Return a snapshot; querying an unseen pair does not mutate state."""
        self._hashable(context, "context")
        self._hashable(action, "action")
        stats = self._stats.get((context, action), _Stats())
        variance = stats.m2 / (stats.count - 1) if stats.count > 1 else 0.0
        return {
            "count": stats.count,
            "mean_reward": stats.mean,
            "sample_variance": variance,
            "prediction_bias": stats.prediction_bias,
        }



@dataclass(frozen=True)
class ActionProbability:
    """A candidate's probability under NOVARA's stochastic policy."""

    action: Hashable
    probability: float
    decision: Decision


class AdaptivePolicy:
    """Probability-producing policy layered over the online decision engine.

    The uniform probability floor guarantees non-zero support for every
    feasible candidate. The policy retains the engine's peer-relative score
    component; that signal is observational and may be selection-biased.
    """

    def __init__(
        self,
        engine: AdaptiveDecisionEngine | None = None,
        *,
        exploration_floor: float = 0.1,
        temperature: float = 0.1,
        strategy: str = "softmax",
    ) -> None:
        self.engine = engine if engine is not None else AdaptiveDecisionEngine()
        self.exploration_floor = self.engine._number(
            exploration_floor, "exploration_floor"
        )
        self.temperature = self.engine._number(temperature, "temperature")
        if strategy not in {"softmax", "greedy_mixture"}:
            raise ValueError("strategy must be 'softmax' or 'greedy_mixture'.")
        self.strategy = strategy
        if not 1e-12 <= self.exploration_floor <= 1.0:
            raise ValueError("exploration_floor must be between 1e-12 and 1.")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive.")

    def distribution(
        self,
        context: Hashable,
        candidates: Iterable[Candidate],
        *,
        budget: float | None = None,
    ) -> tuple[ActionProbability, ...]:
        """Return a normalized probability for every feasible candidate."""
        items = list(candidates)
        if not items:
            raise ValueError("At least one candidate is required.")
        self.engine._hashable(context, "context")
        if budget is not None:
            budget = self.engine._number(budget, "budget")
            if budget < 0:
                raise ValueError("budget must be non-negative.")

        seen: set[Hashable] = set()
        for item in items:
            if not isinstance(item, Candidate):
                raise TypeError("Every candidate must be a Candidate instance.")
            self.engine._hashable(item.action, "candidate action")
            if item.action in seen:
                raise ValueError("Candidate actions must be unique per decision.")
            seen.add(item.action)
            self.engine._number(item.predicted_reward, "predicted_reward")
            cost = self.engine._number(item.cost, "cost")
            if cost < 0:
                raise ValueError("Candidate cost cannot be negative.")

        items = [
            item for item in items
            if budget is None or float(item.cost) <= budget
        ]
        if not items:
            raise ValueError("No candidate fits the supplied budget.")

        # Match the legacy engine's score components before converting the
        # ranking to a stochastic distribution. Peer lift remains observational.
        total_trials = self.engine._context_trials.get(context, 0)
        peer_means = [
            stats.mean for item in items
            if (stats := self.engine._stats.get((context, item.action))) is not None
            and stats.count
        ]
        peer_total = sum(peer_means)
        peer_count = len(peer_means)
        decisions: list[Decision] = []
        for item in items:
            stats = self.engine._stats.get((context, item.action))
            count = stats.count if stats is not None else 0
            bias = stats.prediction_bias if stats is not None else 0.0
            calibrated = float(item.predicted_reward) + bias
            explore = self.engine.exploration * sqrt(
                log(1 + total_trials) / (1 + count)
            )
            peer_mean = (
                (peer_total - stats.mean) / (peer_count - 1)
                if stats is not None and stats.count and peer_count > 1
                else None
            )
            peer_lift = stats.mean - peer_mean if peer_mean is not None else 0.0
            novelty = 1.0 / sqrt(1 + count)
            penalty = self.engine.cost_weight * float(item.cost)
            score = (
                calibrated + explore + self.engine.peer_weight * peer_lift
                + self.engine.novelty_weight * novelty - penalty
            )
            if not all(isfinite(value) for value in (
                calibrated, explore, peer_lift, novelty, penalty, score
            )):
                raise ValueError(
                    "Candidate values produce a non-finite policy score."
                )
            decisions.append(Decision(
                action=item.action,
                score=score,
                predicted_reward=calibrated,
                exploration=explore,
                peer_lift=peer_lift,
                novelty=novelty,
                cost_penalty=penalty,
            ))

        count = len(items)
        floor = self.exploration_floor / count
        if self.strategy == "greedy_mixture":
            best_score = max(item.score for item in decisions)
            winners = [item.score == best_score for item in decisions]
            winner_share = (1.0 - self.exploration_floor) / sum(winners)
            probabilities = [
                floor + (winner_share if winner else 0.0)
                for winner in winners
            ]
        else:
            maximum = max(item.score for item in decisions)
            weights = [
                exp((item.score - maximum) / self.temperature)
                for item in decisions
            ]
            total = sum(weights)
            if not isfinite(total) or total <= 0.0:
                raise ValueError("Candidate scores cannot form a valid distribution.")
            probabilities = [
                floor + (1.0 - self.exploration_floor) * weight / total
                for weight in weights
            ]
        # Normalize once more to remove floating-point accumulation drift.
        probability_total = sum(probabilities)
        return tuple(
            ActionProbability(
                action=item.action,
                probability=probability / probability_total,
                decision=decision,
            )
            for item, decision, probability in zip(items, decisions, probabilities)
        )

    def sample(
        self,
        context: Hashable,
        candidates: Iterable[Candidate],
        *,
        budget: float | None = None,
        rng: random.Random | None = None,
    ) -> ActionProbability:
        """Sample one action and return its exact selection probability."""
        distribution = self.distribution(context, candidates, budget=budget)
        source = rng if rng is not None else random
        draw = source.random()
        cumulative = 0.0
        for item in distribution:
            cumulative += item.probability
            if draw < cumulative:
                return item
        return distribution[-1]
