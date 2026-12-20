"""Feedback-driven evidence selection using NOVARA's persistent adaptive engine."""
from __future__ import annotations

from copy import deepcopy
import random
from dataclasses import dataclass
import hashlib
import math
from typing import Iterable

from novara import AdaptiveDecisionEngine, AdaptivePolicy, Candidate, Decision
from novara_storage import SQLiteExperienceStore
from .retrieval import EvidenceSearchResult


@dataclass(frozen=True)
class SearchLearningDecision:
    decision_id: str
    result: EvidenceSearchResult
    decision: Decision
    predicted_relevance: float
    selection_probability: float


def _query_context(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    normalized = " ".join(query.casefold().split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"search-query:{digest}"


class SearchLearningAdapter:
    """Learn from explicit 0–1 relevance feedback on retrieved evidence.

    The policy samples with a non-zero support floor and persists the exact
    selection propensity alongside each decision. The propensity is not a
    relevance probability. Query contexts are SHA-256 pseudonyms, not anonymity:
    low-entropy queries may be guessed, so do not use sensitive search terms.
    Actions are canonical source URLs. Use one active adapter per database.
    """

    def __init__(
        self,
        experience_store: SQLiteExperienceStore,
        engine: AdaptiveDecisionEngine | None = None,
        *,
        pending_limit: int = 100_000,
        exploration_floor: float = 0.1,
        temperature: float = 0.1,
    ) -> None:
        if isinstance(pending_limit, bool) or not isinstance(pending_limit, int) or pending_limit < 1:
            raise ValueError("pending_limit must be a positive integer.")
        self.store = experience_store
        self.exploration_floor = exploration_floor
        self.temperature = temperature
        self.engine = self.store.load_engine(engine=engine or AdaptiveDecisionEngine())
        self.policy = AdaptivePolicy(
            self.engine,
            exploration_floor=self.exploration_floor,
            temperature=self.temperature,
        )
        self._pending: dict[str, tuple[str, str, float, float | None]] = {}
        for item in self.store.pending_decisions(limit=pending_limit):
            self._pending[str(item["decision_id"])] = (
                str(item["context"]),
                str(item["action"]),
                float(item["predicted_reward"]),
                (float(item["selection_probability"])
                 if item.get("selection_probability") is not None else None),
            )

    @property
    def pending_feedback_count(self) -> int:
        return len(self._pending)

    def choose_evidence(
        self,
        query: str,
        results: Iterable[EvidenceSearchResult],
        *,
        rng: random.Random | None = None,
    ) -> SearchLearningDecision:
        context = _query_context(query)
        by_uri: dict[str, EvidenceSearchResult] = {}
        for result in results:
            if not isinstance(result, EvidenceSearchResult):
                raise TypeError("results must contain EvidenceSearchResult objects.")
            uri = result.record.source_uri
            score = result.score
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or score < 0:
                raise ValueError("BM25 scores must be finite and non-negative.")
            current = by_uri.get(uri)
            if current is None or score > current.score:
                by_uri[uri] = result
        if not by_uri:
            raise ValueError("at least one search result is required.")
        if len(by_uri) > 1000:
            raise ValueError("at most 1000 unique source URLs can be selected in one decision.")

        max_score = max(result.score for result in by_uri.values())
        predictions = {
            uri: (result.score / max_score if max_score > 0 else 0.0)
            for uri, result in by_uri.items()
        }
        candidates = [
            Candidate(action=uri, predicted_reward=predictions[uri])
            for uri in by_uri
        ]
        distribution = self.policy.distribution(context, candidates)
        source = rng if rng is not None else random
        draw = source.random()
        cumulative = 0.0
        selected = distribution[-1]
        for item in distribution:
            cumulative += item.probability
            if draw < cumulative:
                selected = item
                break

        decision = selected.decision
        predicted = predictions[decision.action]
        candidate_stats = []
        for candidate, probability in zip(candidates, distribution):
            stats = self.engine.report(context, candidate.action)
            candidate_stats.append({
                "action": candidate.action,
                "count": stats["count"],
                "mean_reward": stats["mean_reward"],
                "prediction_bias": stats["prediction_bias"],
                "peer_lift": probability.decision.peer_lift,
            })
        policy_state = {
            "schema_version": 1,
            "context_trials": self.engine._context_trials.get(context, 0),
            "engine": {
                "exploration": self.engine.exploration,
                "peer_weight": self.engine.peer_weight,
                "novelty_weight": self.engine.novelty_weight,
                "cost_weight": self.engine.cost_weight,
            },
            "policy": {
                "exploration_floor": self.policy.exploration_floor,
                "temperature": self.policy.temperature,
            },
            "candidate_stats": candidate_stats,
        }
        decision_id = self.store.record_decision(
            context,
            decision,
            predicted_reward=predicted,
            selection_probability=selected.probability,
            candidate_set=candidates,
            policy_state=policy_state,
        )
        self._pending[decision_id] = (
            context, decision.action, predicted, selected.probability,
        )
        return SearchLearningDecision(
            decision_id=decision_id,
            result=by_uri[decision.action],
            decision=decision,
            predicted_relevance=predicted,
            selection_probability=selected.probability,
        )

    def record_feedback(self, decision_id: str, reward: float) -> int:
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            raise TypeError("reward must be a number between 0 and 1.")
        reward = float(reward)
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            raise ValueError("reward must be finite and between 0 and 1.")
        pending = self._pending.get(decision_id)
        if pending is None:
            raise KeyError(f"Unknown or already completed decision_id: {decision_id}")
        context, action, predicted, _selection_probability = pending

        # Apply to a clone first. If the persistent write fails, in-memory state
        # remains unchanged and the same feedback can be retried safely.
        updated_engine = deepcopy(self.engine)
        updated_engine.observe(
            context,
            action,
            reward,
            predicted_reward=predicted,
        )
        observation_id = self.store.record_feedback(decision_id, reward)
        self.engine = updated_engine
        self.policy = AdaptivePolicy(
            updated_engine,
            exploration_floor=self.exploration_floor,
            temperature=self.temperature,
        )
        del self._pending[decision_id]
        return observation_id

    def report(self, query: str, source_uri: str) -> dict[str, float | int]:
        return self.engine.report(_query_context(query), source_uri)
