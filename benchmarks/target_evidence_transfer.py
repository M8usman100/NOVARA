"""Research-only donor transfer vetoed by target-local evidence.

Rewards must be bounded to [0, 1]. Transfer is disabled until the target has
balanced local evidence for every candidate, independently ranks the same
winner as at least two donors, and clears a configured local margin. The
target's own empirical means remain the prediction baseline; donor information
can only make a small, decaying adjustment in the already-supported direction.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from numbers import Real
from typing import Hashable, Iterable, Mapping

from novara import AdaptiveDecisionEngine, Candidate, Decision


@dataclass
class _Stats:
    count: int = 0
    total: float = 0.0

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else 0.0

    def add(self, value: float) -> None:
        self.count += 1
        self.total += value


class TargetEvidenceTransferPolicy:
    """Conservative transfer wrapper; never transfers into an unvalidated target."""

    def __init__(
        self,
        context_groups: Mapping[Hashable, Hashable],
        *,
        target_contexts: Iterable[Hashable],
        min_target_observations: int = 20,
        min_donor_observations: int = 30,
        min_agreeing_donors: int = 2,
        min_margin: float = 0.08,
        transfer_prior: float = 100.0,
        max_transfer_weight: float = 0.10,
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
            raise TypeError("target_contexts must contain hashable contexts") from exc
        if not self.target_contexts or not self.target_contexts.issubset(self.context_groups):
            raise ValueError("target_contexts must be non-empty and configured")
        for value, name in (
            (min_target_observations, "min_target_observations"),
            (min_donor_observations, "min_donor_observations"),
            (min_agreeing_donors, "min_agreeing_donors"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.min_target_observations = min_target_observations
        self.min_donor_observations = min_donor_observations
        self.min_agreeing_donors = min_agreeing_donors
        self.min_margin = self._finite(min_margin, "min_margin")
        self.transfer_prior = self._finite(transfer_prior, "transfer_prior")
        self.max_transfer_weight = self._finite(max_transfer_weight, "max_transfer_weight")
        if not 0.0 <= self.min_margin <= 1.0:
            raise ValueError("min_margin must be in [0, 1]")
        if self.transfer_prior <= 0.0:
            raise ValueError("transfer_prior must be positive")
        if not 0.0 <= self.max_transfer_weight <= 0.10:
            raise ValueError("max_transfer_weight must be in [0, 0.10]")
        self.engine = engine if engine is not None else AdaptiveDecisionEngine()
        self._local: dict[tuple[Hashable, Hashable], _Stats] = {}

    @staticmethod
    def _hashable(value: Hashable, name: str) -> None:
        try:
            hash(value)
        except TypeError as exc:
            raise TypeError(f"{name} must be hashable") from exc

    @staticmethod
    def _finite(value: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        try:
            result = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite") from exc
        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite")
        return result

    def _group(self, context: Hashable) -> Hashable:
        self._hashable(context, "context")
        try:
            return self.context_groups[context]
        except KeyError as exc:
            raise KeyError(f"No context group configured for {context!r}") from exc

    @staticmethod
    def _winner(means: Mapping[Hashable, float], margin: float):
        ranked = sorted(means.items(), key=lambda item: item[1], reverse=True)
        if len(ranked) < 2 or ranked[0][1] - ranked[1][1] < margin:
            return None
        return ranked[0][0]

    def _transfer_means(self, context: Hashable, actions: list[Hashable]):
        group = self._group(context)
        local = {a: self._local.get((context, a), _Stats()) for a in actions}
        # Require balanced target evidence before even considering donor data.
        if any(s.count < self.min_target_observations for s in local.values()):
            return None
        local_means = {a: s.mean for a, s in local.items()}
        local_winner = self._winner(local_means, self.min_margin)
        if local_winner is None:
            return None

        donor_means = []
        for donor, donor_group in self.context_groups.items():
            if donor == context or donor in self.target_contexts or donor_group != group:
                continue
            stats = {a: self._local.get((donor, a), _Stats()) for a in actions}
            if any(s.count < self.min_donor_observations for s in stats.values()):
                continue
            means = {a: s.mean for a, s in stats.items()}
            if self._winner(means, self.min_margin) == local_winner:
                donor_means.append((means, stats[local_winner].count))

        if len(donor_means) < self.min_agreeing_donors:
            return None
        pooled = {}
        for action in actions:
            count = sum(self._local[(donor, action)].count for donor, group_id in self.context_groups.items()
                        if donor != context and donor not in self.target_contexts
                        and group_id == group and (donor, action) in self._local
                        and self._winner(
                            {a: self._local.get((donor, a), _Stats()).mean for a in actions},
                            self.min_margin,
                        ) == local_winner
                        and all(self._local.get((donor, a), _Stats()).count >= self.min_donor_observations
                                for a in actions))
            total = sum(self._local[(donor, action)].total for donor, group_id in self.context_groups.items()
                        if donor != context and donor not in self.target_contexts
                        and group_id == group and (donor, action) in self._local
                        and self._winner(
                            {a: self._local.get((donor, a), _Stats()).mean for a in actions},
                            self.min_margin,
                        ) == local_winner
                        and all(self._local.get((donor, a), _Stats()).count >= self.min_donor_observations
                                for a in actions))
            pooled[action] = total / count if count else local_means[action]

        # Local evidence is the baseline. Donor influence shrinks as target data grows.
        target_count = sum(s.count for s in local.values())
        weight = self.max_transfer_weight * self.transfer_prior / (self.transfer_prior + target_count)
        return {
            action: local_means[action] + weight * (pooled[action] - local_means[action])
            for action in actions
        }

    def choose(self, context: Hashable, candidates: Iterable[Candidate], *, budget: float | None = None) -> Decision:
        self._group(context)
        items = list(candidates)
        if not items:
            raise ValueError("At least one candidate is required")
        seen = set()
        for item in items:
            if not isinstance(item, Candidate):
                raise TypeError("Every candidate must be a Candidate instance")
            self._hashable(item.action, "candidate action")
            self._finite(item.predicted_reward, "predicted_reward")
            cost = self._finite(item.cost, "cost")
            if cost < 0.0:
                raise ValueError("Candidate cost cannot be negative")
            if item.action in seen:
                raise ValueError("Candidate actions must be unique per decision")
            seen.add(item.action)

        if context not in self.target_contexts:
            return self.engine.choose(context, items, budget=budget)
        transferred = self._transfer_means(context, [item.action for item in items])
        if transferred is None:
            return self.engine.choose(context, items, budget=budget)
        adjusted = [Candidate(item.action, transferred[item.action], item.cost) for item in items]
        return self.engine.choose(context, adjusted, budget=budget)

    def update(self, context: Hashable, action: Hashable, reward: float) -> None:
        self._group(context)
        self._hashable(action, "action")
        value = self._finite(reward, "reward")
        if not 0.0 <= value <= 1.0:
            raise ValueError("target-evidence transfer requires rewards in [0, 1]")
        self.engine.observe(context, action, value)
        self._local.setdefault((context, action), _Stats()).add(value)


@dataclass(frozen=True)
class Scenario:
    name: str
    means: dict[str, tuple[float, float]]
    groups: dict[str, str]


def make_scenarios() -> tuple[Scenario, ...]:
    return (
        Scenario("matching", {"d1": (.15, .85), "d2": (.15, .85), "target": (.15, .85)},
                 {"d1": "g", "d2": "g", "target": "g"}),
        Scenario("misleading_consensus", {"d1": (.15, .85), "d2": (.15, .85), "target": (.85, .15)},
                 {"d1": "g", "d2": "g", "target": "g"}),
        Scenario("opposing_donors", {"d1": (.15, .85), "d2": (.85, .15), "target": (.85, .15)},
                 {"d1": "g", "d2": "g", "target": "g"}),
        Scenario("target_shift_after_training", {"d1": (.15, .85), "d2": (.15, .85), "target": (.15, .85)},
                 {"d1": "g", "d2": "g", "target": "g"}),
    )


def run_trial(scenario: Scenario, policy_name: str, seed: int, horizon: int) -> dict:
    engine = AdaptiveDecisionEngine()
    policy = TargetEvidenceTransferPolicy(
        scenario.groups, target_contexts=("target",), engine=engine
    ) if policy_name == "gated" else None
    rng = random.Random(seed)
    regret = 0.0
    contexts = ("d1", "d2", "target")
    for step in range(horizon):
        context = contexts[step % len(contexts)]
        means = scenario.means[context]
        # In the shift scenario, only target's optimal action reverses halfway through.
        if scenario.name == "target_shift_after_training" and context == "target" and step >= horizon // 2:
            means = (means[1], means[0])
        decision = (engine.choose(context, [Candidate(0, .5), Candidate(1, .5)])
                    if policy is None else policy.choose(context, [Candidate(0, .5), Candidate(1, .5)]))
        reward = float(rng.random() < means[int(decision.action)])
        if policy is None:
            engine.observe(context, decision.action, reward)
        else:
            policy.update(context, decision.action, reward)
        regret += max(means) - means[int(decision.action)]
    return {"scenario": scenario.name, "policy": policy_name, "seed": seed, "cumulative_regret": regret}


def paired_summary(rows: list[dict]) -> list[dict]:
    values = {(r["scenario"], r["policy"], int(r["seed"])): float(r["cumulative_regret"]) for r in rows}
    output = []
    for scenario in sorted({key[0] for key in values}):
        seeds = sorted(seed for name, policy, seed in values if name == scenario and policy == "novara")
        differences = [values[(scenario, "gated", seed)] - values[(scenario, "novara", seed)] for seed in seeds]
        mean = statistics.fmean(differences)
        se = statistics.stdev(differences) / math.sqrt(len(differences))
        output.append({"scenario": scenario, "paired_trials": len(seeds), "mean_regret_difference_gated_minus_legacy": mean,
                       "ci95_low": mean - 1.96 * se, "ci95_high": mean + 1.96 * se})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/target-evidence-transfer.csv"))
    args = parser.parse_args()
    if args.seeds < 2 or args.horizon < 100:
        raise ValueError("seeds must be >= 2 and horizon >= 100")
    rows = [run_trial(s, p, seed, args.horizon) for s in make_scenarios()
            for seed in range(args.seeds) for p in ("novara", "gated")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((args.output, rows), (args.output.with_name("target-evidence-transfer-paired.csv"), paired_summary(rows))):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for item in paired_summary(rows):
        print(f"{item['scenario']:26} diff={item['mean_regret_difference_gated_minus_legacy']:.2f} "
              f"95% CI=[{item['ci95_low']:.2f}, {item['ci95_high']:.2f}]")


if __name__ == "__main__":
    main()
