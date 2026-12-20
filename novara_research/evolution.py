"""Holdout-gated parameter proposals from logged search relevance feedback."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any, Iterable, Mapping

from .off_policy import compare_logged_configurations, evaluate_logged_policy


@dataclass(frozen=True)
class SearchPolicyConfig:
    exploration: float = 0.8
    peer_weight: float = 0.25
    novelty_weight: float = 0.1
    cost_weight: float = 0.05
    temperature: float = 0.1
    exploration_floor: float = 0.1

    def __post_init__(self) -> None:
        values = asdict(self)
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
        if min(self.exploration, self.peer_weight, self.novelty_weight, self.cost_weight) < 0.0:
            raise ValueError("engine weights must be non-negative.")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        if not 1e-12 <= self.exploration_floor <= 1.0:
            raise ValueError("exploration_floor must be between 1e-12 and 1.")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def key(self) -> tuple[float, ...]:
        return tuple(float(value) for value in asdict(self).values())


def candidate_configurations(
    baseline: SearchPolicyConfig = SearchPolicyConfig(),
) -> tuple[SearchPolicyConfig, ...]:
    """Generate a deterministic one-parameter-at-a-time development set."""
    found = {baseline.key(): baseline}
    engine_fields = ("exploration", "peer_weight", "novelty_weight", "cost_weight")
    for field in engine_fields:
        value = getattr(baseline, field)
        for factor in (0.0, 0.5, 1.5, 2.0):
            config = replace(baseline, **{field: value * factor})
            found[config.key()] = config
    for factor in (0.5, 0.75, 1.5, 2.0):
        config = replace(baseline, temperature=baseline.temperature * factor)
        found[config.key()] = config
    return tuple(found[key] for key in sorted(
        found, key=lambda item: (item != baseline.key(), item)
    ))


def _split_contexts(
    rows: list[Mapping[str, Any]],
    development_fraction: float,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], int]:
    """Chronologically split complete query contexts without cross-split leakage."""
    by_context: dict[str, list[Mapping[str, Any]]] = {}
    timestamps: list[float] = []
    for row in rows:
        context = row.get("context")
        if not isinstance(context, str) or not context:
            raise ValueError("logged context must be a non-empty string.")
        timestamp = row.get("selected_at")
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            raise ValueError("complete logged decisions require finite selected_at timestamps.")
        by_context.setdefault(context, []).append(row)
        timestamps.append(float(timestamp))

    if len(by_context) < 4:
        raise ValueError("at least four complete query contexts are required for a holdout split.")
    ordered_times = sorted(timestamps)
    cutoff_index = max(1, min(len(ordered_times) - 1, int(len(ordered_times) * development_fraction) - 1))
    cutoff = ordered_times[cutoff_index]

    development_contexts = {
        context for context, group in by_context.items()
        if max(float(row["selected_at"]) for row in group) <= cutoff
    }
    holdout_contexts = {
        context for context, group in by_context.items()
        if min(float(row["selected_at"]) for row in group) > cutoff
    }
    excluded = len(by_context) - len(development_contexts) - len(holdout_contexts)
    development = [
        row for context in sorted(development_contexts)
        for row in by_context[context]
    ]
    holdout = [
        row for context in sorted(holdout_contexts)
        for row in by_context[context]
    ]
    return development, holdout, excluded


def run_search_policy_evolution(
    history: Iterable[Mapping[str, Any]],
    *,
    baseline: SearchPolicyConfig = SearchPolicyConfig(),
    development_fraction: float = 0.7,
    min_contexts_per_split: int = 10,
    min_effective_sample_size: float = 20.0,
    bootstrap_samples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Select on development contexts and test one frozen candidate on holdout.

    Only complete observed decisions with candidate and policy-state snapshots
    participate. Query contexts crossing the chronological cutoff are excluded
    rather than leaked into both splits. The holdout is evaluated once after
    development selection; it is never used to tune candidate parameters.
    """
    if isinstance(development_fraction, bool) or not isinstance(development_fraction, (int, float)):
        raise TypeError("development_fraction must be a number.")
    development_fraction = float(development_fraction)
    if not math.isfinite(development_fraction) or not 0.5 <= development_fraction <= 0.9:
        raise ValueError("development_fraction must be between 0.5 and 0.9.")
    if isinstance(min_contexts_per_split, bool) or not isinstance(min_contexts_per_split, int) or min_contexts_per_split < 2:
        raise ValueError("min_contexts_per_split must be an integer >= 2.")
    if isinstance(min_effective_sample_size, bool) or not isinstance(min_effective_sample_size, (int, float)):
        raise TypeError("min_effective_sample_size must be a finite non-negative number.")
    min_effective_sample_size = float(min_effective_sample_size)
    if not math.isfinite(min_effective_sample_size) or min_effective_sample_size < 0.0:
        raise ValueError("min_effective_sample_size must be a finite non-negative number.")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be an integer >= 100.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    rows = list(history)
    complete = [
        row for row in rows
        if isinstance(row, Mapping)
        and row.get("status") == "observed"
        and row.get("reward") is not None
        and row.get("candidate_set") is not None
        and row.get("selection_probability") is not None
        and isinstance(row.get("policy_state"), Mapping)
    ]
    development, holdout, excluded_contexts = _split_contexts(
        complete, development_fraction,
    )
    dev_contexts = len({row["context"] for row in development})
    test_contexts = len({row["context"] for row in holdout})
    if dev_contexts < min_contexts_per_split or test_contexts < min_contexts_per_split:
        raise ValueError(
            "chronological split has too few disjoint query contexts: "
            f"development={dev_contexts}, holdout={test_contexts}, "
            f"required={min_contexts_per_split} each."
        )

    # Validate the baseline and all complete rows before candidate ranking.
    evaluate_logged_policy(
        development, baseline.to_dict(), bootstrap_samples=None, seed=seed,
        min_contexts=min_contexts_per_split, min_effective_sample_size=0.0,
    )
    ranking: list[dict[str, Any]] = []
    for config in candidate_configurations(baseline):
        estimate = evaluate_logged_policy(
            development, config.to_dict(), bootstrap_samples=None, seed=seed,
            min_contexts=min_contexts_per_split,
            min_effective_sample_size=0.0,
        )
        supported = (
            estimate.unique_contexts >= min_contexts_per_split
            and estimate.effective_sample_size >= min_effective_sample_size
            and estimate.target_support_rate == 1.0
        )
        if supported:
            ranking.append({
                "configuration": config.to_dict(),
                "snips": estimate.snips,
                "effective_sample_size": estimate.effective_sample_size,
                "valid_decisions": estimate.valid_decisions,
                "unique_contexts": estimate.unique_contexts,
            })
    if not ranking:
        raise ValueError("no candidate configuration met development support and ESS requirements.")
    ranking.sort(key=lambda item: (
        -float(item["snips"]),
        tuple(item["configuration"][key] for key in (
            "exploration", "peer_weight", "novelty_weight", "cost_weight",
            "temperature", "exploration_floor",
        )),
    ))
    selected = SearchPolicyConfig(**ranking[0]["configuration"])
    paired = compare_logged_configurations(
        holdout, selected.to_dict(), baseline.to_dict(),
        bootstrap_samples=bootstrap_samples, seed=seed,
        min_contexts=min_contexts_per_split,
        min_effective_sample_size=min_effective_sample_size,
    )
    promoted = selected != baseline and paired.promotion_eligible
    return {
        "experiment": "novara-search-feedback-policy-evolution-v1",
        "total_decisions": len(rows),
        "complete_decisions": len(complete),
        "development_decisions": len(development),
        "holdout_decisions": len(holdout),
        "development_contexts": dev_contexts,
        "holdout_contexts": test_contexts,
        "excluded_cross_split_contexts": excluded_contexts,
        "candidate_count": len(candidate_configurations(baseline)),
        "baseline_configuration": baseline.to_dict(),
        "selected_configuration": selected.to_dict(),
        "development_ranking": ranking,
        "holdout_comparison": asdict(paired),
        "promotion_eligible": promoted,
        "requires_human_approval": True,
        "automatic_adoption": False,
        "holdout_used_for_tuning": False,
    }
