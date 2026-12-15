"""Research-only hierarchical sharing of action evidence across declared-similar contexts.

The policy pools observations only within explicit context groups and uses a
leave-one-context-out empirical prior. It never pools a context's own evidence
into that context's prior. Rewards are bounded to [0, 1].
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Hashable, Iterable, Mapping

from novara import AdaptiveDecisionEngine, Candidate, Decision


@dataclass
class _Aggregate:
    count: int = 0
    total: float = 0.0

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else 0.0

    def add(self, reward: float) -> None:
        self.count += 1
        self.total += reward


class HierarchicalContextPolicy:
    """NOVARA with explicit, leave-one-context-out sharing between contexts.

    `context_groups` is supplied by the caller. Contexts in different groups
    remain isolated. The pooled prior's influence decreases as local evidence
    accumulates. This is an experimental heuristic, not automatic similarity
    discovery or a causal estimator.
    """

    def __init__(
        self,
        context_groups: Mapping[Hashable, Hashable],
        *,
        prior_strength: float = 4.0,
        engine: AdaptiveDecisionEngine | None = None,
    ) -> None:
        if not isinstance(context_groups, Mapping) or not context_groups:
            raise ValueError("context_groups must be a non-empty mapping")
        self.context_groups = dict(context_groups)
        for context, group in self.context_groups.items():
            self._check_hashable(context, "context")
            self._check_hashable(group, "context group")
        self.prior_strength = self._finite(prior_strength, "prior_strength")
        if self.prior_strength <= 0:
            raise ValueError("prior_strength must be positive")
        self.engine = engine if engine is not None else AdaptiveDecisionEngine()
        self._local: dict[tuple[Hashable, Hashable], _Aggregate] = {}
        self._pooled: dict[tuple[Hashable, Hashable], _Aggregate] = {}

    @staticmethod
    def _check_hashable(value: Hashable, name: str) -> None:
        try:
            hash(value)
        except TypeError as exc:
            raise TypeError(f"{name} must be hashable") from exc

    @staticmethod
    def _finite(value: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number")
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite")
        return result

    def _group(self, context: Hashable) -> Hashable:
        self._check_hashable(context, "context")
        try:
            return self.context_groups[context]
        except KeyError as exc:
            raise KeyError(f"No context group configured for {context!r}") from exc

    def choose(
        self,
        context: Hashable,
        candidates: Iterable[Candidate],
        *,
        budget: float | None = None,
    ) -> Decision:
        group = self._group(context)
        items = list(candidates)
        adjusted = []
        for candidate in items:
            self._check_hashable(candidate.action, "candidate action")
            base = self._finite(candidate.predicted_reward, "predicted_reward")
            local = self._local.get((context, candidate.action), _Aggregate())
            pooled = self._pooled.get((group, candidate.action), _Aggregate())
            other_count = pooled.count - local.count
            other_total = pooled.total - local.total
            prediction = base
            if other_count > 0:
                other_mean = other_total / other_count
                share = other_count / (
                    other_count + self.prior_strength + local.count
                )
                prediction = base + share * (other_mean - base)
            adjusted.append(Candidate(
                candidate.action, prediction, candidate.cost
            ))
        return self.engine.choose(context, adjusted, budget=budget)

    def update(self, context: Hashable, action: Hashable, reward: float) -> None:
        group = self._group(context)
        self._check_hashable(action, "action")
        value = self._finite(reward, "reward")
        if not 0.0 <= value <= 1.0:
            raise ValueError("hierarchical transfer requires rewards in [0, 1]")
        # Update the engine first; only commit aggregate evidence if it succeeds.
        self.engine.observe(context, action, value)
        self._local.setdefault((context, action), _Aggregate()).add(value)
        self._pooled.setdefault((group, action), _Aggregate()).add(value)


@dataclass(frozen=True)
class Scenario:
    name: str
    means: dict[str, tuple[float, float]]
    groups: dict[str, str]


def make_scenarios() -> tuple[Scenario, ...]:
    return (
        Scenario(
            "similar_contexts",
            {"source": (0.15, 0.85), "target": (0.15, 0.85),
             "isolated": (0.85, 0.15)},
            {"source": "shared", "target": "shared", "isolated": "isolated"},
        ),
        Scenario(
            "unrelated_isolation",
            {"source": (0.15, 0.85), "target": (0.85, 0.15),
             "isolated": (0.55, 0.45)},
            {"source": "source", "target": "target", "isolated": "isolated"},
        ),
        Scenario(
            "negative_transfer",
            {"source": (0.15, 0.85), "target": (0.85, 0.15),
             "isolated": (0.55, 0.45)},
            {"source": "shared", "target": "shared", "isolated": "isolated"},
        ),
    )


def run_trial(scenario: Scenario, policy_name: str, seed: int,
              horizon: int) -> dict[str, float | int | str]:
    engine = AdaptiveDecisionEngine()
    if policy_name == "novara":
        policy = None
    elif policy_name == "hierarchical":
        policy = HierarchicalContextPolicy(scenario.groups, engine=engine)
    else:
        raise ValueError(f"Unknown policy: {policy_name}")
    rng = random.Random(seed)
    regret = 0.0
    contexts = ("source", "target", "isolated")
    for step in range(horizon):
        context = contexts[step % len(contexts)]
        means = scenario.means[context]
        candidates = [Candidate(0, 0.5), Candidate(1, 0.5)]
        if policy is None:
            decision = engine.choose(context, candidates)
        else:
            decision = policy.choose(context, candidates)
        reward = float(rng.random() < means[int(decision.action)])
        if policy is None:
            engine.observe(context, decision.action, reward)
        else:
            policy.update(context, decision.action, reward)
        regret += max(means) - means[int(decision.action)]
    return {
        "scenario": scenario.name, "policy": policy_name, "seed": seed,
        "cumulative_regret": regret,
    }


def paired_summary(rows: list[dict]) -> list[dict]:
    values = {
        (row["scenario"], row["policy"], int(row["seed"])):
        float(row["cumulative_regret"]) for row in rows
    }
    result = []
    for scenario in sorted({key[0] for key in values}):
        seeds = sorted(
            seed for name, policy, seed in values
            if name == scenario and policy == "novara"
            and (scenario, "hierarchical", seed) in values
        )
        differences = [
            values[(scenario, "hierarchical", seed)]
            - values[(scenario, "novara", seed)] for seed in seeds
        ]
        mean = statistics.fmean(differences)
        se = statistics.stdev(differences) / math.sqrt(len(differences))
        result.append({
            "scenario": scenario, "paired_trials": len(seeds),
            "mean_regret_difference_hierarchical_minus_legacy": mean,
            "ci95_low": mean - 1.96 * se, "ci95_high": mean + 1.96 * se,
        })
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write empty benchmark results")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmarks(seeds: int, horizon: int, output: Path) -> list[dict]:
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 2:
        raise ValueError("seeds must be an integer >= 2")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 100:
        raise ValueError("horizon must be an integer >= 100")
    rows = []
    for scenario in make_scenarios():
        for seed in range(seeds):
            for name in ("novara", "hierarchical"):
                rows.append(run_trial(scenario, name, seed, horizon))
    write_csv(output, rows)
    write_csv(
        output.with_name("hierarchical-transfer-paired.csv"),
        paired_summary(rows),
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=3000)
    parser.add_argument(
        "--output", type=Path,
        default=Path("benchmark-results/hierarchical-transfer.csv"),
    )
    args = parser.parse_args()
    rows = run_benchmarks(args.seeds, args.horizon, args.output)
    for row in paired_summary(rows):
        print(
            f"{row['scenario']:24} "
            f"hierarchical-minus-legacy="
            f"{row['mean_regret_difference_hierarchical_minus_legacy']:.2f} "
            f"95% CI=[{row['ci95_low']:.2f}, {row['ci95_high']:.2f}]"
        )


if __name__ == "__main__":
    main()
