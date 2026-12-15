"""Context-aware, context-local change-detection experiment.

Research-only: detectors are keyed by (context, arm), so a shift in one
context cannot directly reset learned statistics in another context.
Rewards are bounded to [0, 1]. No production NOVARA code is modified.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Hashable

from novara import AdaptiveDecisionEngine, Candidate


@dataclass
class _Cusum:
    count: int = 0
    mean: float = 0.0
    upward: float = 0.0
    downward: float = 0.0

    def update(self, reward: float, *, delta: float, threshold: float,
               min_observations: int) -> bool:
        residual = reward - self.mean
        self.count += 1
        self.mean += residual / self.count
        if self.count < min_observations:
            return False
        self.upward = max(0.0, self.upward + residual - delta)
        self.downward = max(0.0, self.downward - residual - delta)
        return self.upward >= threshold or self.downward >= threshold


class ContextualNovara:
    """NOVARA baseline with one engine shared across context-keyed histories."""

    def __init__(self, arms: int) -> None:
        self.arms = arms
        self.engine = AdaptiveDecisionEngine()
        self.prediction = 0.5

    def select(self, context: Hashable) -> int:
        candidates = [Candidate(i, self.prediction) for i in range(self.arms)]
        return self.engine.choose(context, candidates).action

    def update(self, context: Hashable, arm: int, reward: float) -> None:
        self.engine.observe(context, arm, reward, predicted_reward=self.prediction)


class ContextLocalReset(ContextualNovara):
    """Fixed-threshold CUSUM keyed independently by context and arm."""

    def __init__(self, arms: int, *, delta: float = 0.05,
                 threshold: float = 22.0, min_observations: int = 30) -> None:
        super().__init__(arms)
        for value, name, positive in (
            (delta, "delta", False), (threshold, "threshold", True)
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(value) or (value <= 0 if positive else value < 0):
                raise ValueError(f"{name} must be finite and {'positive' if positive else 'non-negative'}")
        if isinstance(min_observations, bool) or not isinstance(min_observations, int):
            raise TypeError("min_observations must be an integer")
        if min_observations < 2:
            raise ValueError("min_observations must be >= 2")
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.min_observations = min_observations
        self.detectors: dict[tuple[Hashable, int], _Cusum] = {}
        self.detection_steps: list[tuple[int, Hashable, int]] = []
        self.step = 0

    def update(self, context: Hashable, arm: int, reward: float) -> None:
        if isinstance(arm, bool) or not isinstance(arm, int):
            raise TypeError("arm must be an integer")
        if not 0 <= arm < self.arms:
            raise ValueError("arm is outside the configured action range")
        reward = self.engine._number(reward, "reward")
        if not 0.0 <= reward <= 1.0:
            raise ValueError("change detector requires rewards in [0, 1]")
        self.step += 1
        key = (context, arm)
        detector = self.detectors.setdefault(key, _Cusum())
        if detector.update(
            reward, delta=self.delta, threshold=self.threshold,
            min_observations=self.min_observations,
        ):
            self.detection_steps.append((self.step, context, arm))
            self.engine._stats.pop((context, arm), None)
            self.detectors[key] = _Cusum(count=1, mean=reward)
        super().update(context, arm, reward)


@dataclass(frozen=True)
class ContextScenario:
    name: str
    before: dict[str, tuple[float, ...]]
    after: dict[str, tuple[float, ...]]
    switch_at: int | None = None

    @property
    def arms(self) -> int:
        return len(next(iter(self.before.values())))

    def means(self, context: str, step: int) -> tuple[float, ...]:
        if self.switch_at is not None and step >= self.switch_at:
            return self.after[context]
        return self.before[context]


def make_scenarios(horizon: int) -> tuple[ContextScenario, ...]:
    before = {
        "new": (0.20, 0.35, 0.55, 0.75),
        "returning": (0.75, 0.55, 0.35, 0.20),
    }
    shifted_new = {
        "new": (0.75, 0.55, 0.35, 0.20),
        "returning": before["returning"],
    }
    shifted_both = {
        "new": (0.75, 0.55, 0.35, 0.20),
        "returning": (0.20, 0.35, 0.55, 0.75),
    }
    return (
        ContextScenario("context_stationary", before, before),
        ContextScenario("one_context_shift", before, shifted_new, horizon // 2),
        ContextScenario("both_contexts_shift", before, shifted_both, horizon // 2),
    )


def run_trial(scenario: ContextScenario, policy_name: str, seed: int,
              horizon: int) -> dict[str, float | int | str]:
    if policy_name == "novara":
        policy: ContextualNovara = ContextualNovara(scenario.arms)
    elif policy_name == "context_local_reset":
        policy = ContextLocalReset(scenario.arms)
    else:
        raise ValueError(f"Unknown policy: {policy_name}")
    rng = random.Random(seed)
    regret = 0.0
    for step in range(horizon):
        context = "new" if step % 2 == 0 else "returning"
        means = scenario.means(context, step)
        arm = policy.select(context)
        reward = float(rng.random() < means[arm])
        policy.update(context, arm, reward)
        regret += max(means) - means[arm]
    detections = getattr(policy, "detection_steps", [])
    return {
        "scenario": scenario.name, "policy": policy_name, "seed": seed,
        "cumulative_regret": regret,
        "detection_count": len(detections),
        "new_context_detections": sum(item[1] == "new" for item in detections),
        "returning_context_detections": sum(item[1] == "returning" for item in detections),
        "first_detection_step": detections[0][0] if detections else -1,
    }


def paired_summary(rows: list[dict]) -> list[dict]:
    grouped = {(row["scenario"], row["policy"], row["seed"]): float(row["cumulative_regret"])
               for row in rows}
    result = []
    for scenario in sorted({key[0] for key in grouped}):
        seeds = sorted(seed for name, policy, seed in grouped
                       if name == scenario and policy == "novara"
                       and (scenario, "context_local_reset", seed) in grouped)
        differences = [grouped[(scenario, "context_local_reset", seed)]
                       - grouped[(scenario, "novara", seed)] for seed in seeds]
        mean = statistics.fmean(differences)
        se = statistics.stdev(differences) / math.sqrt(len(differences))
        result.append({
            "scenario": scenario, "paired_trials": len(seeds),
            "mean_regret_difference_local_minus_legacy": mean,
            "ci95_low": mean - 1.96 * se, "ci95_high": mean + 1.96 * se,
        })
    return result


def run_benchmarks(seeds: int, horizon: int, output: Path) -> list[dict]:
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 2:
        raise ValueError("seeds must be an integer >= 2")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 100:
        raise ValueError("horizon must be an integer >= 100")
    rows = []
    for scenario in make_scenarios(horizon):
        for seed in range(seeds):
            for policy in ("novara", "context_local_reset"):
                rows.append(run_trial(scenario, policy, seed, horizon))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    paired = paired_summary(rows)
    paired_path = output.with_name("context-local-reset-paired.csv")
    with paired_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=4000)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/context-local-reset.csv"))
    args = parser.parse_args()
    rows = run_benchmarks(args.seeds, args.horizon, args.output)
    for row in paired_summary(rows):
        print(f"{row['scenario']:24} local-minus-legacy="
              f"{row['mean_regret_difference_local_minus_legacy']:.2f} "
              f"95% CI=[{row['ci95_low']:.2f}, {row['ci95_high']:.2f}]")
    for scenario in sorted({row["scenario"] for row in rows}):
        selected = [row for row in rows if row["scenario"] == scenario
                    and row["policy"] == "context_local_reset"]
        print(f"{scenario}: detections={statistics.fmean(row['detection_count'] for row in selected):.2f}/run")


if __name__ == "__main__":
    main()
