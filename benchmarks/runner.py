"""Reproducible multi-armed bandit benchmarks for NOVARA.

All policies receive the same action set and reward feedback. The reward
probabilities are hidden from policies; only the simulator uses them to draw
rewards and calculate the per-round oracle benchmark.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from novara import AdaptiveDecisionEngine, AdaptivePolicy, Candidate


@dataclass(frozen=True)
class Scenario:
    name: str
    arms: int
    horizon: int

    def expected_rewards(self, step: int) -> list[float]:
        raise NotImplementedError

    def sample_reward(self, arm: int, expected_reward: float, rng: random.Random) -> float:
        return float(rng.random() < expected_reward)


@dataclass(frozen=True)
class StationaryScenario(Scenario):
    means: tuple[float, ...]

    def expected_rewards(self, step: int) -> list[float]:
        return list(self.means)


@dataclass(frozen=True)
class DriftingScenario(Scenario):
    base_means: tuple[float, ...]
    amplitude: float = 0.18
    period: int = 250

    def expected_rewards(self, step: int) -> list[float]:
        phase = 2.0 * math.pi * step / self.period
        values = [
            mean + self.amplitude * math.sin(phase + index * 1.7)
            for index, mean in enumerate(self.base_means)
        ]
        return [min(0.95, max(0.05, value)) for value in values]


@dataclass(frozen=True)
class AbruptShiftScenario(Scenario):
    before: tuple[float, ...]
    after: tuple[float, ...]
    switch_fraction: float = 0.5

    def expected_rewards(self, step: int) -> list[float]:
        switch_at = max(1, int(self.horizon * self.switch_fraction))
        return list(self.before if step < switch_at else self.after)


@dataclass(frozen=True)
class RotatingBestScenario(Scenario):
    base_means: tuple[float, ...]
    segment_fraction: float = 0.25

    def expected_rewards(self, step: int) -> list[float]:
        segment = max(1, int(self.horizon * self.segment_fraction))
        shift = (step // segment) % self.arms
        return [
            self.base_means[(index - shift) % self.arms]
            for index in range(self.arms)
        ]


@dataclass(frozen=True)
class BetaScenario(Scenario):
    means: tuple[float, ...]
    concentration: float = 12.0

    def expected_rewards(self, step: int) -> list[float]:
        return list(self.means)

    def sample_reward(self, arm: int, expected_reward: float, rng: random.Random) -> float:
        mean = expected_reward
        return rng.betavariate(mean * self.concentration, (1.0 - mean) * self.concentration)


@dataclass(frozen=True)
class MixtureBetaScenario(Scenario):
    means: tuple[float, ...]
    core_concentration: float = 24.0
    broad_concentration: float = 2.0
    broad_probability: float = 0.05

    def expected_rewards(self, step: int) -> list[float]:
        return list(self.means)

    def sample_reward(self, arm: int, expected_reward: float, rng: random.Random) -> float:
        concentration = (
            self.broad_concentration
            if rng.random() < self.broad_probability
            else self.core_concentration
        )
        mean = expected_reward
        return rng.betavariate(mean * concentration, (1.0 - mean) * concentration)


class Policy:
    name = "policy"

    def select(self) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, arms: int, rng: random.Random) -> None:
        self.arms = arms
        self.rng = rng

    def select(self) -> int:
        return self.rng.randrange(self.arms)

    def update(self, arm: int, reward: float) -> None:
        pass


class GreedyPolicy(Policy):
    name = "greedy"

    def __init__(self, arms: int, rng: random.Random) -> None:
        self.rng = rng
        self.counts = [0] * arms
        self.means = [0.0] * arms

    def select(self) -> int:
        untried = [i for i, count in enumerate(self.counts) if count == 0]
        if untried:
            return untried[0]
        best = max(self.means)
        tied = [i for i, value in enumerate(self.means) if value == best]
        return self.rng.choice(tied)

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        n = self.counts[arm]
        self.means[arm] += (reward - self.means[arm]) / n


class EpsilonGreedyPolicy(GreedyPolicy):
    name = "epsilon_greedy"

    def __init__(self, arms: int, rng: random.Random, epsilon: float = 0.1) -> None:
        super().__init__(arms, rng)
        self.epsilon = epsilon

    def select(self) -> int:
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(len(self.counts))
        return super().select()


class UCB1Policy(GreedyPolicy):
    name = "ucb1"

    def select(self) -> int:
        untried = [i for i, count in enumerate(self.counts) if count == 0]
        if untried:
            return untried[0]
        total = sum(self.counts)
        scores = [
            mean + math.sqrt(2.0 * math.log(total) / count)
            for mean, count in zip(self.means, self.counts)
        ]
        best = max(scores)
        tied = [i for i, value in enumerate(scores) if value == best]
        return self.rng.choice(tied)


class NovaraPolicy(Policy):
    name = "novara"

    def __init__(self, arms: int, *, ablation: str | None = None) -> None:
        self.arms = arms
        weights = {
            "no_exploration": {"exploration": 0.0},
            "no_peer_lift": {"peer_weight": 0.0},
            "no_novelty": {"novelty_weight": 0.0},
        }
        if ablation is not None and ablation not in weights:
            raise ValueError(f"Unknown NOVARA ablation: {ablation}")
        self.engine = AdaptiveDecisionEngine(**(weights.get(ablation, {})))
        self.context = "benchmark"
        self.last_prediction = 0.5

    def select(self) -> int:
        # The policy receives no true arm means. A constant prior is used for
        # every arm, so only observed feedback can differentiate actions.
        candidates = [
            Candidate(action=index, predicted_reward=self.last_prediction)
            for index in range(self.arms)
        ]
        return self.engine.choose(self.context, candidates).action

    def update(self, arm: int, reward: float) -> None:
        self.engine.observe(
            self.context, arm, reward, predicted_reward=self.last_prediction
        )


class NovaraV2Policy(Policy):
    """Stochastic NOVARA policy with a uniform action-support floor."""

    name = "novara_v2"

    def __init__(self, arms: int, rng: random.Random) -> None:
        self.arms = arms
        self.rng = rng
        self.engine = AdaptiveDecisionEngine()
        self.policy = AdaptivePolicy(self.engine, exploration_floor=0.1, temperature=0.1)
        self.context = "benchmark"
        self.last_prediction = 0.5

    def select(self) -> int:
        candidates = [
            Candidate(action=index, predicted_reward=self.last_prediction)
            for index in range(self.arms)
        ]
        return self.policy.sample(
            self.context, candidates, rng=self.rng
        ).action

    def update(self, arm: int, reward: float) -> None:
        self.engine.observe(
            self.context, arm, reward, predicted_reward=self.last_prediction
        )



class DiscountedNovaraPolicy(Policy):
    """Experimental recency-weighted NOVARA policy for non-stationary rewards.

    Per-arm effective counts and reward sums are exponentially discounted
    before each new observation. This policy is benchmark-only; it does not
    change the production engine or its persistence format.
    """

    def __init__(
        self,
        arms: int,
        *,
        gamma: float = 0.99,
        peer_weight: float = 0.25,
    ) -> None:
        if not 0.0 < gamma < 1.0:
            raise ValueError("gamma must be between 0 and 1.")
        if peer_weight < 0.0 or not math.isfinite(peer_weight):
            raise ValueError("peer_weight must be finite and non-negative.")
        self.arms = arms
        self.gamma = gamma
        self.peer_weight = peer_weight
        self.counts = [0.0] * arms
        self.reward_sums = [0.0] * arms
        self.exploration = 0.8
        self.novelty_weight = 0.1

    def select(self) -> int:
        means = [
            self.reward_sums[i] / self.counts[i] if self.counts[i] else 0.5
            for i in range(self.arms)
        ]
        observed = [i for i, count in enumerate(self.counts) if count > 0.0]
        peer_total = sum(means[i] for i in observed)
        peer_count = len(observed)
        total = sum(self.counts)
        scores = []
        for i in range(self.arms):
            count = self.counts[i]
            explore = self.exploration * math.sqrt(math.log1p(total) / (1.0 + count))
            peer_lift = (
                means[i] - (peer_total - means[i]) / (peer_count - 1)
                if count > 0.0 and peer_count > 1 else 0.0
            )
            novelty = 1.0 / math.sqrt(1.0 + count)
            scores.append(
                means[i] + explore + self.peer_weight * peer_lift
                + self.novelty_weight * novelty
            )
        best = max(scores)
        return scores.index(best)

    def update(self, arm: int, reward: float) -> None:
        for i in range(self.arms):
            self.counts[i] *= self.gamma
            self.reward_sums[i] *= self.gamma
        self.counts[arm] += 1.0
        self.reward_sums[arm] += reward


POLICY_FACTORIES: tuple[tuple[str, Callable[[int, random.Random], Policy]], ...] = (
    ("random", lambda arms, rng: RandomPolicy(arms, rng)),
    ("greedy", lambda arms, rng: GreedyPolicy(arms, rng)),
    ("epsilon_greedy", lambda arms, rng: EpsilonGreedyPolicy(arms, rng)),
    ("ucb1", lambda arms, rng: UCB1Policy(arms, rng)),
    ("novara", lambda arms, rng: NovaraPolicy(arms)),
    ("novara_v2", lambda arms, rng: NovaraV2Policy(arms, rng)),
    ("novara_discounted_099", lambda arms, rng: DiscountedNovaraPolicy(arms, gamma=0.99)),
    ("novara_discounted_099_no_peer", lambda arms, rng: DiscountedNovaraPolicy(arms, gamma=0.99, peer_weight=0.0)),
    ("novara_discounted_0995", lambda arms, rng: DiscountedNovaraPolicy(arms, gamma=0.995)),
    ("novara_no_exploration", lambda arms, rng: NovaraPolicy(arms, ablation="no_exploration")),
    ("novara_no_peer_lift", lambda arms, rng: NovaraPolicy(arms, ablation="no_peer_lift")),
    ("novara_no_novelty", lambda arms, rng: NovaraPolicy(arms, ablation="no_novelty")),
)


def make_scenarios(horizon: int) -> tuple[Scenario, ...]:
    base = (0.20, 0.35, 0.50, 0.65, 0.80)
    close_gap = (0.46, 0.48, 0.50, 0.52, 0.54)
    many_arms = tuple(0.15 + index * (0.65 / 19) for index in range(20))
    return (
        StationaryScenario("stationary", len(base), horizon, base),
        DriftingScenario("drifting", len(base), horizon, base),
        StationaryScenario("heldout_close_gap", len(close_gap), horizon, close_gap),
        AbruptShiftScenario(
            "heldout_abrupt_shift", len(base), horizon,
            before=(0.15, 0.25, 0.40, 0.60, 0.80),
            after=(0.80, 0.60, 0.40, 0.25, 0.15),
        ),
        RotatingBestScenario(
            "heldout_rotating_best", len(base), horizon,
            base_means=base,
        ),
        StationaryScenario("heldout_20_arms", len(many_arms), horizon, many_arms),
        BetaScenario("heldout_beta_continuous", len(base), horizon, base),
        MixtureBetaScenario("heldout_beta_mixture", len(base), horizon, base),
    )


def run_trial(
    scenario: Scenario,
    policy_name: str,
    seed: int,
) -> dict[str, float | int | str]:
    policy_seed = random.Random(seed ^ 0x5A17)
    reward_rng = random.Random(seed)
    factory = dict(POLICY_FACTORIES)[policy_name]
    policy = factory(scenario.arms, policy_seed)
    cumulative_reward = 0.0
    cumulative_regret = 0.0

    for step in range(scenario.horizon):
        expected_rewards = scenario.expected_rewards(step)
        arm = policy.select()
        reward = scenario.sample_reward(arm, expected_rewards[arm], reward_rng)
        policy.update(arm, reward)
        cumulative_reward += reward
        cumulative_regret += max(expected_rewards) - expected_rewards[arm]

    return {
        "scenario": scenario.name,
        "policy": policy_name,
        "seed": seed,
        "horizon": scenario.horizon,
        "cumulative_reward": cumulative_reward,
        "cumulative_regret": cumulative_regret,
        "average_reward": cumulative_reward / scenario.horizon,
        "average_regret": cumulative_regret / scenario.horizon,
    }


def summarize(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    groups: dict[tuple[str, str], list[dict[str, float | int | str]]] = {}
    for row in rows:
        groups.setdefault((str(row["scenario"]), str(row["policy"])), []).append(row)

    summaries: list[dict[str, float | int | str]] = []
    for (scenario, policy), group in sorted(groups.items()):
        regrets = [float(row["cumulative_regret"]) for row in group]
        rewards = [float(row["cumulative_reward"]) for row in group]
        n = len(group)
        regret_mean = statistics.fmean(regrets)
        reward_mean = statistics.fmean(rewards)
        regret_se = statistics.stdev(regrets) / math.sqrt(n) if n > 1 else 0.0
        reward_se = statistics.stdev(rewards) / math.sqrt(n) if n > 1 else 0.0
        summaries.append({
            "scenario": scenario,
            "policy": policy,
            "trials": n,
            "mean_cumulative_regret": regret_mean,
            "regret_ci95_low": regret_mean - 1.96 * regret_se,
            "regret_ci95_high": regret_mean + 1.96 * regret_se,
            "mean_cumulative_reward": reward_mean,
            "reward_ci95_low": reward_mean - 1.96 * reward_se,
            "reward_ci95_high": reward_mean + 1.96 * reward_se,
        })
    return summaries


def paired_comparisons(
    rows: list[dict[str, float | int | str]],
    reference_policy: str = "novara",
) -> list[dict[str, float | int | str]]:
    """Compare per-seed regret; negative differences favor reference_policy."""
    grouped = {
        (str(row["scenario"]), str(row["policy"]), int(row["seed"])):
            float(row["cumulative_regret"])
        for row in rows
    }
    scenarios = sorted({key[0] for key in grouped})
    policies = sorted({key[1] for key in grouped})
    results = []
    for scenario in scenarios:
        for policy in policies:
            if policy == reference_policy:
                continue
            seeds = sorted(
                seed for name, candidate_policy, seed in grouped
                if name == scenario and candidate_policy == reference_policy
                and (scenario, policy, seed) in grouped
            )
            if len(seeds) < 2:
                continue
            differences = [
                grouped[(scenario, reference_policy, seed)]
                - grouped[(scenario, policy, seed)]
                for seed in seeds
            ]
            mean = statistics.fmean(differences)
            se = statistics.stdev(differences) / math.sqrt(len(differences))
            results.append({
                "scenario": scenario,
                "reference_policy": reference_policy,
                "comparison_policy": policy,
                "paired_trials": len(differences),
                "mean_regret_difference": mean,
                "ci95_low": mean - 1.96 * se,
                "ci95_high": mean + 1.96 * se,
            })
    return results


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write an empty benchmark result.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmarks(seeds: int, horizon: int, output_dir: Path) -> tuple[list[dict], list[dict]]:
    if seeds < 2:
        raise ValueError("seeds must be at least 2 to estimate confidence intervals.")
    if horizon < 1:
        raise ValueError("horizon must be positive.")

    raw: list[dict] = []
    for scenario in make_scenarios(horizon):
        for seed in range(seeds):
            for policy_name, _ in POLICY_FACTORIES:
                raw.append(run_trial(scenario, policy_name, seed))

    summary = summarize(raw)
    paired = (
        paired_comparisons(raw, reference_policy="novara")
        + paired_comparisons(raw, reference_policy="novara_v2")
        + paired_comparisons(raw, reference_policy="novara_discounted_099")
    )
    write_csv(output_dir / "raw_results.csv", raw)
    write_csv(output_dir / "summary.csv", summary)
    write_csv(output_dir / "paired_comparisons.csv", paired)
    return raw, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark-results"))
    args = parser.parse_args()

    _, summary = run_benchmarks(args.seeds, args.horizon, args.output_dir)
    print(f"Completed {len(summary)} scenario/policy comparisons.")
    for row in summary:
        print(
            f"{row['scenario']:10} {row['policy']:15} "
            f"regret={row['mean_cumulative_regret']:.2f} "
            f"95% CI=[{row['regret_ci95_low']:.2f}, {row['regret_ci95_high']:.2f}] "
            f"reward={row['mean_cumulative_reward']:.2f}"
        )
    print(f"CSV files written to: {args.output_dir}")


if __name__ == "__main__":
    main()
