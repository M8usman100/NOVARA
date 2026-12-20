"""Off-policy evaluation for logged search-source decisions.

Estimates static BM25-top and uniform baselines from stochastic NOVARA logs.
This is contextual-bandit evaluation, not a causal claim about long-term effects.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any


@dataclass(frozen=True)
class OffPolicyEstimate:
    target_policy: str
    total_decisions: int
    valid_decisions: int
    skipped_pending: int
    skipped_incomplete: int
    unique_contexts: int
    behavior_reward_mean: float
    ips: float
    snips: float | None
    behavior_minus_snips: float | None
    effective_sample_size: float
    positive_weight_decisions: int
    target_support_rate: float
    max_raw_importance_weight: float
    max_used_importance_weight: float
    weight_clipped_count: int
    confidence_intervals: dict[str, tuple[float, float] | None]
    bootstrap_samples: int
    bootstrap_valid_replicates: int
    bootstrap_valid_fraction: float
    comparison_passed: bool
    eligibility_reasons: tuple[str, ...]


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value.")
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _target_probability(policy: str, action: str, candidates: list[dict[str, Any]]) -> float:
    if policy == "uniform":
        return 1.0 / len(candidates)
    if policy != "bm25_top":
        raise ValueError("target_policy must be 'bm25_top' or 'uniform'.")
    best = max(candidate["predicted_reward"] for candidate in candidates)
    top_actions = [
        candidate["action"] for candidate in candidates
        if candidate["predicted_reward"] == best
    ]
    return 1.0 / len(top_actions) if action in top_actions else 0.0


def evaluate_logged_policy(
    history: Iterable[Mapping[str, Any]],
    target_policy: str,
    *,
    max_weight: float | None = None,
    bootstrap_samples: int = 1000,
    seed: int = 0,
    min_contexts: int = 10,
    min_effective_sample_size: float = 20.0,
) -> OffPolicyEstimate:
    """Estimate a target baseline from logged decisions using IPS/SNIPS.

    Candidate snapshots and behavior propensities are required. Legacy records
    without either field are skipped, as are pending decisions. Bootstrap
    intervals resample whole query-context groups to account for repeated
    decisions under the same query.
    """
    if target_policy not in ("bm25_top", "uniform"):
        raise ValueError("target_policy must be 'bm25_top' or 'uniform'.")
    if max_weight is not None:
        max_weight = _finite_number(max_weight, "max_weight")
        if max_weight <= 0.0:
            raise ValueError("max_weight must be greater than zero.")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be an integer >= 100.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if isinstance(min_contexts, bool) or not isinstance(min_contexts, int) or min_contexts < 1:
        raise ValueError("min_contexts must be an integer >= 1.")
    min_effective_sample_size = _finite_number(
        min_effective_sample_size, "min_effective_sample_size"
    )
    if min_effective_sample_size < 0.0:
        raise ValueError("min_effective_sample_size must be non-negative.")

    rows = list(history)
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    skipped_pending = 0
    skipped_incomplete = 0
    raw_weights: list[float] = []
    used_weights: list[float] = []
    rewards: list[float] = []
    clipped_count = 0

    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("each history entry must be a mapping.")
        if row.get("status") != "observed" or row.get("reward") is None:
            skipped_pending += 1
            continue
        candidates = row.get("candidate_set")
        behavior_probability = row.get("selection_probability")
        if candidates is None or behavior_probability is None:
            skipped_incomplete += 1
            continue
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 1000:
            raise ValueError("candidate_set must contain 1–1000 candidates.")
        context = row.get("context")
        if not isinstance(context, str) or not context:
            raise ValueError("logged context must be a non-empty string.")
        action = row.get("action")
        if not isinstance(action, str):
            raise TypeError("logged action must be a source URL string.")
        reward = _finite_number(row["reward"], "reward")
        if not 0.0 <= reward <= 1.0:
            raise ValueError("reward must be between 0 and 1.")
        behavior_probability = _finite_number(
            behavior_probability, "selection_probability"
        )
        if not 0.0 < behavior_probability <= 1.0:
            raise ValueError("selection_probability must be in (0, 1].")

        seen_actions: set[str] = set()
        normalized_candidates: list[dict[str, Any]] = []
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise TypeError("each candidate snapshot must be a mapping.")
            candidate_action = candidate.get("action")
            if not isinstance(candidate_action, str) or not candidate_action:
                raise ValueError("candidate action must be a non-empty source URL.")
            if candidate_action in seen_actions:
                raise ValueError("candidate snapshot contains duplicate actions.")
            seen_actions.add(candidate_action)
            prediction = _finite_number(
                candidate.get("predicted_reward"), "candidate predicted_reward"
            )
            if not 0.0 <= prediction <= 1.0:
                raise ValueError("candidate predicted_reward must be between 0 and 1.")
            cost = _finite_number(candidate.get("cost", 0.0), "candidate cost")
            if cost < 0.0:
                raise ValueError("candidate cost must be non-negative.")
            normalized_candidates.append({
                "action": candidate_action,
                "predicted_reward": prediction,
                "cost": cost,
            })
        if action not in seen_actions:
            raise ValueError("selected action is absent from its candidate snapshot.")

        target_probability = _target_probability(
            target_policy, action, normalized_candidates
        )
        raw_weight = target_probability / behavior_probability
        used_weight = min(raw_weight, max_weight) if max_weight is not None else raw_weight
        if used_weight < raw_weight:
            clipped_count += 1
        raw_weights.append(raw_weight)
        used_weights.append(used_weight)
        rewards.append(reward)
        grouped[context].append({"weight": used_weight, "reward": reward})

    valid = len(rewards)
    if not valid:
        raise ValueError("no completed decisions with candidate snapshots and propensities.")

    sum_weights = math.fsum(used_weights)
    weighted_reward = math.fsum(
        weight * reward for weight, reward in zip(used_weights, rewards)
    )
    ips = weighted_reward / valid
    snips = weighted_reward / sum_weights if sum_weights > 0.0 else None
    weight_square_sum = math.fsum(weight * weight for weight in used_weights)
    ess = (sum_weights * sum_weights / weight_square_sum) if weight_square_sum > 0.0 else 0.0
    behavior_mean = statistics.fmean(rewards)
    delta = behavior_mean - snips if snips is not None else None

    confidence_intervals: dict[str, tuple[float, float] | None] = {
        "ips": None,
        "snips": None,
        "behavior_minus_snips": None,
    }
    contexts = list(grouped)
    bootstrap_ips: list[float] = []
    bootstrap_snips: list[float] = []
    bootstrap_deltas: list[float] = []
    if len(contexts) >= 2:
        rng = random.Random(seed)
        for _ in range(bootstrap_samples):
            sampled_contexts = [rng.choice(contexts) for _ in contexts]
            sampled_rows = [
                item for context in sampled_contexts for item in grouped[context]
            ]
            sample_count = len(sampled_rows)
            sample_weight = math.fsum(item["weight"] for item in sampled_rows)
            sample_weighted_reward = math.fsum(
                item["weight"] * item["reward"] for item in sampled_rows
            )
            sample_behavior_mean = statistics.fmean(
                item["reward"] for item in sampled_rows
            )
            bootstrap_ips.append(sample_weighted_reward / sample_count)
            if sample_weight > 0.0:
                sample_snips = sample_weighted_reward / sample_weight
                bootstrap_snips.append(sample_snips)
                bootstrap_deltas.append(sample_behavior_mean - sample_snips)
        if bootstrap_ips:
            confidence_intervals["ips"] = (
                _percentile(bootstrap_ips, 0.025),
                _percentile(bootstrap_ips, 0.975),
            )
        if bootstrap_snips:
            confidence_intervals["snips"] = (
                _percentile(bootstrap_snips, 0.025),
                _percentile(bootstrap_snips, 0.975),
            )
            confidence_intervals["behavior_minus_snips"] = (
                _percentile(bootstrap_deltas, 0.025),
                _percentile(bootstrap_deltas, 0.975),
            )

    bootstrap_valid_replicates = len(bootstrap_snips)
    bootstrap_valid_fraction = bootstrap_valid_replicates / bootstrap_samples
    positive_weight_decisions = sum(weight > 0.0 for weight in used_weights)
    target_support_rate = positive_weight_decisions / valid

    reasons: list[str] = []
    if clipped_count:
        reasons.append("importance weights were clipped; this estimate is biased")
    if len(contexts) < min_contexts:
        reasons.append(f"need at least {min_contexts} unique query contexts")
    if len(contexts) < 2:
        reasons.append("need at least 2 unique query contexts for clustered confidence intervals")
    if bootstrap_valid_fraction < 0.9:
        reasons.append("fewer than 90% of bootstrap replicates had target-policy support")
    if ess < min_effective_sample_size:
        reasons.append(
            f"effective sample size {ess:.2f} is below {min_effective_sample_size:.2f}"
        )
    delta_interval = confidence_intervals["behavior_minus_snips"]
    if delta_interval is None or delta_interval[0] <= 0.0:
        reasons.append("behavior policy has not shown a positive lower 95% bound over target")
    comparison_passed = not reasons

    return OffPolicyEstimate(
        target_policy=target_policy,
        total_decisions=len(rows),
        valid_decisions=valid,
        skipped_pending=skipped_pending,
        skipped_incomplete=skipped_incomplete,
        unique_contexts=len(contexts),
        behavior_reward_mean=behavior_mean,
        ips=ips,
        snips=snips,
        behavior_minus_snips=delta,
        effective_sample_size=ess,
        positive_weight_decisions=positive_weight_decisions,
        target_support_rate=target_support_rate,
        max_raw_importance_weight=max(raw_weights),
        max_used_importance_weight=max(used_weights),
        weight_clipped_count=clipped_count,
        confidence_intervals=confidence_intervals,
        bootstrap_samples=bootstrap_samples,
        bootstrap_valid_replicates=bootstrap_valid_replicates,
        bootstrap_valid_fraction=bootstrap_valid_fraction,
        comparison_passed=comparison_passed,
        eligibility_reasons=tuple(reasons),
    )
