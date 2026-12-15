"""Research-only transfer gated by agreement across independent donor contexts.

Rewards are bounded to [0, 1]. A target receives no transferred prior unless
at least two sufficiently observed donor contexts independently rank the same
action first with a minimum empirical margin. This is a conservative heuristic,
not a guarantee against an unseen target context being different.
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


class AgreementGatedContextPolicy:
    """NOVARA with transfer only after independent donor-ranking agreement."""

    def __init__(
        self,
        context_groups: Mapping[Hashable, Hashable],
        *,
        target_contexts: Iterable[Hashable],
        min_donor_observations: int = 20,
        min_agreeing_donors: int = 2,
        min_margin: float = 0.10,
        prior_strength: float = 20.0,
        max_transfer_weight: float = 0.25,
        engine: AdaptiveDecisionEngine | None = None,
    ) -> None:
        if not isinstance(context_groups, Mapping) or not context_groups:
            raise ValueError("context_groups must be a non-empty mapping")
        self.context_groups = dict(context_groups)
        for context, group in self.context_groups.items():
            self._hashable(context, "context")
            self._hashable(group, "context group")
        try:
            self.target_contexts = frozenset(target_contexts)
        except TypeError as exc:
            raise TypeError("target_contexts must be an iterable of hashable contexts") from exc
        if not self.target_contexts:
            raise ValueError("target_contexts must not be empty")
        if not self.target_contexts.issubset(self.context_groups):
            raise ValueError("Every target context must have a configured context group")
        for value, name in (
            (min_donor_observations, "min_donor_observations"),
            (min_agreeing_donors, "min_agreeing_donors"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.min_donor_observations = min_donor_observations
        self.min_agreeing_donors = min_agreeing_donors
        self.min_margin = self._finite(min_margin, "min_margin")
        self.prior_strength = self._finite(prior_strength, "prior_strength")
        self.max_transfer_weight = self._finite(
            max_transfer_weight, "max_transfer_weight"
        )
        if not 0.0 <= self.min_margin <= 1.0:
            raise ValueError("min_margin must be in [0, 1]")
        if self.prior_strength <= 0.0:
            raise ValueError("prior_strength must be positive")
        if not 0.0 <= self.max_transfer_weight <= 1.0:
            raise ValueError("max_transfer_weight must be in [0, 1]")
        self.engine = engine if engine is not None else AdaptiveDecisionEngine()
        self._local: dict[tuple[Hashable, Hashable], _Aggregate] = {}

    @staticmethod
    def _hashable(value: Hashable, name: str) -> None:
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
        self._hashable(context, "context")
        try:
            return self.context_groups[context]
        except KeyError as exc:
            raise KeyError(f"No context group configured for {context!r}") from exc

    def _donor_evidence(self, context: Hashable, actions: list[Hashable]):
        group = self._group(context)
        donors: dict[Hashable, dict[Hashable, _Aggregate]] = {}
        for donor in self.context_groups:
            if (
                donor == context
                or donor in self.target_contexts
                or self.context_groups[donor] != group
            ):
                continue
            evidence = {
                action: self._local.get((donor, action), _Aggregate())
                for action in actions
            }
            # A total-count threshold is unsafe: one arm can be ranked from
            # only a handful of selected observations. Require balanced
            # evidence for every candidate before trusting a donor ranking.
            if all(
                evidence[action].count >= self.min_donor_observations
                for action in actions
            ):
                donors[donor] = evidence
        if len(donors) < self.min_agreeing_donors:
            return None

        winners = []
        for evidence in donors.values():
            ranked = sorted(
                ((stats.mean, action) for action, stats in evidence.items()
                 if stats.count),
                key=lambda item: item[0],
                reverse=True,
            )
            if len(ranked) < 2:
                continue
            if ranked[0][0] - ranked[1][0] >= self.min_margin:
                winners.append(ranked[0][1])
        if len(winners) < self.min_agreeing_donors:
            return None
        # max() preserves first-seen order on ties; avoid set iteration so
        # identical data always produces the same gate decision.
        winner = max(winners, key=winners.count)
        if winners.count(winner) < self.min_agreeing_donors:
            return None

        # Do not let dissenting donors dilute or distort the consensus prior.
        agreeing_donors = [
            evidence for evidence in donors.values()
            if self._ranked_winner(evidence) == winner
        ]
        pooled = {}
        for action in actions:
            samples = [
                evidence[action] for evidence in agreeing_donors
                if evidence[action].count
            ]
            count = sum(item.count for item in samples)
            pooled[action] = (
                sum(item.total for item in samples) / count if count else 0.0
            )
        ordered = sorted(
            pooled.items(), key=lambda item: item[1], reverse=True
        )
        if len(ordered) < 2 or ordered[0][0] != winner:
            return None
        if ordered[0][1] - ordered[1][1] < self.min_margin:
            return None
        return pooled, sum(
            evidence[winner].count for evidence in agreeing_donors
        )

    def _ranked_winner(self, evidence: Mapping[Hashable, _Aggregate]):
        ranked = sorted(
            ((stats.mean, action) for action, stats in evidence.items()
             if stats.count),
            key=lambda item: item[0],
            reverse=True,
        )
        if len(ranked) < 2:
            return None
        if ranked[0][0] - ranked[1][0] < self.min_margin:
            return None
        return ranked[0][1]

    def choose(
        self,
        context: Hashable,
        candidates: Iterable[Candidate],
        *,
        budget: float | None = None,
    ) -> Decision:
        self._group(context)
        items = list(candidates)
        if not items:
            raise ValueError("At least one candidate is required")
        for item in items:
            if not isinstance(item, Candidate):
                raise TypeError("Every candidate must be a Candidate instance")
            self._hashable(item.action, "candidate action")
        # Donor contexts are evidence sources only; transfer is applied solely
        # to explicitly designated recipient contexts.
        if context not in self.target_contexts:
            return self.engine.choose(context, items, budget=budget)
        evidence = self._donor_evidence(context, [item.action for item in items])
        if evidence is None:
            return self.engine.choose(context, items, budget=budget)

        pooled, donor_count = evidence
        adjusted = []
        for item in items:
            local = self._local.get((context, item.action), _Aggregate())
            weight = min(
                self.max_transfer_weight,
                donor_count / (donor_count + self.prior_strength + local.count),
            )
            prediction = self._finite(item.predicted_reward, "predicted_reward")
            prediction += weight * (pooled[item.action] - prediction)
            adjusted.append(Candidate(item.action, prediction, item.cost))
        return self.engine.choose(context, adjusted, budget=budget)

    def update(self, context: Hashable, action: Hashable, reward: float) -> None:
        self._group(context)
        self._hashable(action, "action")
        value = self._finite(reward, "reward")
        if not 0.0 <= value <= 1.0:
            raise ValueError("agreement-gated transfer requires rewards in [0, 1]")
        self.engine.observe(context, action, value)
        self._local.setdefault((context, action), _Aggregate()).add(value)


@dataclass(frozen=True)
class Scenario:
    name: str
    means: dict[str, tuple[float, float]]
    groups: dict[str, str]


def make_scenarios() -> tuple[Scenario, ...]:
    return (
        Scenario(
            "similar_donors",
            {"donor_a": (0.15, 0.85), "donor_b": (0.15, 0.85),
             "target": (0.15, 0.85), "isolated": (0.85, 0.15)},
            {"donor_a": "shared", "donor_b": "shared",
             "target": "shared", "isolated": "isolated"},
        ),
        Scenario(
            "misleading_consensus",
            {"donor_a": (0.15, 0.85), "donor_b": (0.15, 0.85),
             "target": (0.85, 0.15), "isolated": (0.55, 0.45)},
            {"donor_a": "shared", "donor_b": "shared",
             "target": "shared", "isolated": "isolated"},
        ),
        Scenario(
            "opposing_donors",
            {"donor_a": (0.15, 0.85), "donor_b": (0.85, 0.15),
             "target": (0.85, 0.15), "isolated": (0.55, 0.45)},
            {"donor_a": "shared", "donor_b": "shared",
             "target": "shared", "isolated": "isolated"},
        ),
        Scenario(
            "unrelated_isolation",
            {"donor_a": (0.15, 0.85), "donor_b": (0.15, 0.85),
             "target": (0.15, 0.85), "isolated": (0.85, 0.15)},
            {"donor_a": "a", "donor_b": "b",
             "target": "target", "isolated": "isolated"},
        ),
    )


def run_trial(scenario: Scenario, policy_name: str, seed: int,
              horizon: int) -> dict[str, float | int | str]:
    engine = AdaptiveDecisionEngine()
    policy = (
        AgreementGatedContextPolicy(
            scenario.groups, target_contexts=("target",), engine=engine
        )
        if policy_name == "gated" else None
    )
    if policy_name not in ("novara", "gated"):
        raise ValueError(f"Unknown policy: {policy_name}")
    rng = random.Random(seed)
    regret = 0.0
    contexts = ("donor_a", "donor_b", "target", "isolated")
    for step in range(horizon):
        context = contexts[step % len(contexts)]
        means = scenario.means[context]
        candidates = [Candidate(0, 0.5), Candidate(1, 0.5)]
        decision = (
            engine.choose(context, candidates) if policy is None
            else policy.choose(context, candidates)
        )
        reward = float(rng.random() < means[int(decision.action)])
        if policy is None:
            engine.observe(context, decision.action, reward)
        else:
            policy.update(context, decision.action, reward)
        regret += max(means) - means[int(decision.action)]
    return {"scenario": scenario.name, "policy": policy_name,
            "seed": seed, "cumulative_regret": regret}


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
            and (scenario, "gated", seed) in values
        )
        differences = [
            values[(scenario, "gated", seed)] -
            values[(scenario, "novara", seed)] for seed in seeds
        ]
        mean = statistics.fmean(differences)
        se = statistics.stdev(differences) / math.sqrt(len(differences))
        result.append({
            "scenario": scenario, "paired_trials": len(seeds),
            "mean_regret_difference_gated_minus_legacy": mean,
            "ci95_low": mean - 1.96 * se, "ci95_high": mean + 1.96 * se,
        })
    return result


def run_benchmarks(seeds: int, horizon: int, output: Path) -> list[dict]:
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 2:
        raise ValueError("seeds must be an integer >= 2")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 100:
        raise ValueError("horizon must be an integer >= 100")
    rows = [
        run_trial(scenario, policy, seed, horizon)
        for scenario in make_scenarios()
        for seed in range(seeds)
        for policy in ("novara", "gated")
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, data in (
        (output, rows),
        (output.with_name("agreement-gated-transfer-paired.csv"),
         paired_summary(rows)),
    ):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=3000)
    parser.add_argument("--output", type=Path,
                        default=Path("benchmark-results/agreement-gated-transfer.csv"))
    args = parser.parse_args()
    rows = run_benchmarks(args.seeds, args.horizon, args.output)
    for item in paired_summary(rows):
        print(
            f"{item['scenario']:24} "
            f"gated-minus-legacy={item['mean_regret_difference_gated_minus_legacy']:.2f} "
            f"95% CI=[{item['ci95_low']:.2f}, {item['ci95_high']:.2f}]"
        )


if __name__ == "__main__":
    main()
