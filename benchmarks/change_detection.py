"""Benchmark-only Page-Hinkley change-detection experiment.

This module does not modify NOVARA's production policy or public API.
The detector observes selected-arm rewards only; simulator means are used
solely to sample rewards and calculate pseudo-regret.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

from benchmarks.runner import Scenario, make_scenarios, NovaraPolicy


@dataclass
class _ArmDetector:
    count: int = 0
    mean: float = 0.0
    upward: float = 0.0
    downward: float = 0.0

    def update(self, reward: float, *, delta: float, threshold: float,
               min_observations: int) -> bool:
        previous_mean = self.mean
        self.count += 1
        self.mean += (reward - self.mean) / self.count
        if self.count < min_observations:
            return False
        self.upward = max(0.0, self.upward + reward - previous_mean - delta)
        self.downward = max(0.0, self.downward + previous_mean - reward - delta)
        return self.upward > threshold or self.downward > threshold


class ChangeDetectionNovaraPolicy(NovaraPolicy):
    """NOVARA with per-arm two-sided Page-Hinkley alarms and full reset."""

    def __init__(self, arms: int, *, delta: float = 0.02,
                 threshold: float = 5.0, min_observations: int = 20) -> None:
        super().__init__(arms)
        for value, name, allow_zero in (
            (delta, "delta", True), (threshold, "threshold", False)
        ):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
                qualifier = "non-negative" if allow_zero else "positive"
                raise ValueError(f"{name} must be finite and {qualifier}")
        if (isinstance(min_observations, bool)
                or not isinstance(min_observations, int)
                or min_observations < 2):
            raise ValueError("min_observations must be an integer >= 2")
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.min_observations = min_observations
        self.detectors = [_ArmDetector() for _ in range(arms)]
        self.detection_steps: list[int] = []
        self.step = 0

    def update(self, arm: int, reward: float) -> None:
        self.step += 1
        alarm = self.detectors[arm].update(
            reward,
            delta=self.delta,
            threshold=self.threshold,
            min_observations=self.min_observations,
        )
        if alarm:
            self.detection_steps.append(self.step)
            # Reset learned action statistics, then retain the triggering sample.
            from novara import AdaptiveDecisionEngine
            self.engine = AdaptiveDecisionEngine()
            self.detectors = [_ArmDetector() for _ in range(self.arms)]
            self.detectors[arm].update(
                reward,
                delta=self.delta,
                threshold=self.threshold,
                min_observations=self.min_observations,
            )
        super().update(arm, reward)


def run_trial(scenario: Scenario, policy_name: str, seed: int,
              *, delta: float = 0.02, threshold: float = 5.0,
              min_observations: int = 20) -> dict[str, float | int | str]:
    reward_rng = random.Random(seed)
    if policy_name == "novara":
        policy = NovaraPolicy(scenario.arms)
    elif policy_name == "novara_change_detection":
        policy = ChangeDetectionNovaraPolicy(
            scenario.arms, delta=delta, threshold=threshold,
            min_observations=min_observations,
        )
    else:
        raise ValueError(f"Unknown policy: {policy_name}")

    cumulative_reward = 0.0
    cumulative_regret = 0.0
    for step in range(scenario.horizon):
        expected = scenario.expected_rewards(step)
        arm = policy.select()
        reward = scenario.sample_reward(arm, expected[arm], reward_rng)
        policy.update(arm, reward)
        cumulative_reward += reward
        cumulative_regret += max(expected) - expected[arm]

    detections = getattr(policy, "detection_steps", [])
    return {
        "scenario": scenario.name,
        "policy": policy_name,
        "seed": seed,
        "cumulative_reward": cumulative_reward,
        "cumulative_regret": cumulative_regret,
        "detection_count": len(detections),
        "first_detection_step": detections[0] if detections else -1,
    }


def run_benchmarks(seeds: int, horizon: int, output: Path) -> list[dict]:
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 2:
        raise ValueError("seeds must be an integer >= 2")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    rows = []
    for scenario in make_scenarios(horizon):
        for seed in range(seeds):
            for name in ("novara", "novara_change_detection"):
                rows.append(run_trial(scenario, name, seed))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["scenario"], row["policy"]), []).append(row)
    result = []
    for (scenario, policy), group in sorted(groups.items()):
        regrets = [float(row["cumulative_regret"]) for row in group]
        detections = [int(row["detection_count"]) for row in group]
        result.append({
            "scenario": scenario,
            "policy": policy,
            "trials": len(group),
            "mean_regret": statistics.fmean(regrets),
            "mean_detections": statistics.fmean(detections),
            "seeds_with_detection": sum(value > 0 for value in detections),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/change-detection.csv"))
    args = parser.parse_args()
    rows = run_benchmarks(args.seeds, args.horizon, args.output)
    for row in summarize(rows):
        print(
            f"{row['scenario']:24} {row['policy']:24} "
            f"regret={row['mean_regret']:.2f} "
            f"mean_detections={row['mean_detections']:.2f} "
            f"seeds_detected={row['seeds_with_detection']}/{row['trials']}"
        )
    print(f"CSV written to: {args.output}")


if __name__ == "__main__":
    main()
