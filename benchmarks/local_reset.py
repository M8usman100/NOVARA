"""Variance-aware, arm-local change-detection experiment.

Research-only wrapper. Rewards are bounded to [0, 1]. A detected shift
clears only the selected arm's learned statistics; other arms are preserved.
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
class _ArmCusum:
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


class VarianceAwareLocalResetPolicy(NovaraPolicy):
    """Per-arm Page-Hinkley-style detector with arm-local model reset.

    The conservative threshold is designed for bounded stochastic rewards;
    it is fixed before the matched-seed evaluation and is not auto-tuned.
    """

    def __init__(self, arms: int, *, delta: float = 0.05,
                 threshold: float = 18.0, min_observations: int = 30) -> None:
        if isinstance(arms, bool) or not isinstance(arms, int):
            raise TypeError("arms must be an integer")
        if arms < 1:
            raise ValueError("arms must be positive")
        super().__init__(arms)
        for value, name, allow_zero in (
            (delta, "delta", True), (threshold, "threshold", False)
        ):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")
            try:
                numeric = float(value)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be finite") from exc
            if not math.isfinite(numeric) or (numeric < 0 if allow_zero else numeric <= 0):
                raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}")
        if isinstance(min_observations, bool) or not isinstance(min_observations, int):
            raise TypeError("min_observations must be an integer")
        if min_observations < 2:
            raise ValueError("min_observations must be >= 2")
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.min_observations = min_observations
        self.detectors = [_ArmCusum() for _ in range(arms)]
        self.detection_steps: list[int] = []
        self.step = 0

    def update(self, arm: int, reward: float) -> None:
        if isinstance(arm, bool) or not isinstance(arm, int):
            raise TypeError("arm must be an integer")
        if not 0 <= arm < self.arms:
            raise ValueError("arm is outside the configured action range")
        reward = self.engine._number(reward, "reward")
        if not 0.0 <= reward <= 1.0:
            raise ValueError("change detector requires rewards in [0, 1]")
        self.step += 1
        detector = self.detectors[arm]
        alarm = detector.update(
            reward, delta=self.delta, threshold=self.threshold,
            min_observations=self.min_observations,
        )
        if alarm:
            self.detection_steps.append(self.step)
            # Keep all unaffected arms' statistics and detector state.
            self.engine._stats.pop((self.context, arm), None)
            self.detectors[arm] = _ArmCusum(count=1, mean=reward)
        super().update(arm, reward)


def run_trial(scenario: Scenario, policy_name: str, seed: int,
              *, delta: float = 0.05, threshold: float = 18.0,
              min_observations: int = 30) -> dict[str, float | int | str]:
    reward_rng = random.Random(seed)
    if policy_name == "novara":
        policy = NovaraPolicy(scenario.arms)
    elif policy_name == "novara_local_reset":
        policy = VarianceAwareLocalResetPolicy(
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
        "scenario": scenario.name, "policy": policy_name, "seed": seed,
        "cumulative_reward": cumulative_reward,
        "cumulative_regret": cumulative_regret,
        "detection_count": len(detections),
        "first_detection_step": detections[0] if detections else -1,
    }


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((str(row["scenario"]), str(row["policy"])), []).append(row)
    result = []
    for (scenario, policy), group in sorted(groups.items()):
        regrets = [float(row["cumulative_regret"]) for row in group]
        detections = [int(row["detection_count"]) for row in group]
        mean = statistics.fmean(regrets)
        se = statistics.stdev(regrets) / math.sqrt(len(regrets))
        result.append({
            "scenario": scenario, "policy": policy, "trials": len(group),
            "mean_regret": mean, "regret_ci95_low": mean - 1.96 * se,
            "regret_ci95_high": mean + 1.96 * se,
            "mean_detections": statistics.fmean(detections),
            "seeds_with_detection": sum(value > 0 for value in detections),
        })
    return result


def paired_comparisons(rows: list[dict]) -> list[dict]:
    grouped = {
        (str(row["scenario"]), str(row["policy"]), int(row["seed"])):
        float(row["cumulative_regret"]) for row in rows
    }
    results = []
    for scenario in sorted({key[0] for key in grouped}):
        seeds = sorted(
            seed for name, policy, seed in grouped
            if name == scenario and policy == "novara"
            and (scenario, "novara_local_reset", seed) in grouped
        )
        if len(seeds) < 2:
            continue
        differences = [
            grouped[(scenario, "novara_local_reset", seed)]
            - grouped[(scenario, "novara", seed)] for seed in seeds
        ]
        mean = statistics.fmean(differences)
        se = statistics.stdev(differences) / math.sqrt(len(differences))
        results.append({
            "scenario": scenario, "paired_trials": len(seeds),
            "mean_regret_difference_local_minus_legacy": mean,
            "ci95_low": mean - 1.96 * se, "ci95_high": mean + 1.96 * se,
        })
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty result set")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmarks(seeds: int, horizon: int, output: Path) -> list[dict]:
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 2:
        raise ValueError("seeds must be an integer >= 2")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    rows = []
    for scenario in make_scenarios(horizon):
        for seed in range(seeds):
            for name in ("novara", "novara_local_reset"):
                rows.append(run_trial(scenario, name, seed))
    write_csv(output, rows)
    write_csv(output.with_name("local-reset-summary.csv"), summarize(rows))
    write_csv(output.with_name("local-reset-paired.csv"), paired_comparisons(rows))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/local-reset.csv"))
    args = parser.parse_args()
    rows = run_benchmarks(args.seeds, args.horizon, args.output)
    for row in summarize(rows):
        print(
            f"{row['scenario']:24} {row['policy']:20} "
            f"regret={row['mean_regret']:.2f} "
            f"95% CI=[{row['regret_ci95_low']:.2f}, {row['regret_ci95_high']:.2f}] "
            f"mean_detections={row['mean_detections']:.2f} "
            f"seeds_detected={row['seeds_with_detection']}/{row['trials']}"
        )
    for row in paired_comparisons(rows):
        print(
            f"PAIRED {row['scenario']:24} "
            f"local-minus-legacy={row['mean_regret_difference_local_minus_legacy']:.2f} "
            f"95% CI=[{row['ci95_low']:.2f}, {row['ci95_high']:.2f}]"
        )


if __name__ == "__main__":
    main()
