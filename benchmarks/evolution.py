"""Conservative parameter evolution through isolated, paired experiments.
Only numeric engine parameters are proposed. This module never edits source code,
executes generated code, changes defaults, or adopts a candidate automatically.
"""
from __future__ import annotations
import argparse, json, math, random, statistics
from dataclasses import replace
from pathlib import Path
from novara import Candidate
from novara_evolution import EngineConfig
from benchmarks.runner import Scenario, make_scenarios

_FIELDS = ("exploration", "peer_weight", "novelty_weight", "cost_weight")

def candidate_configs(baseline: EngineConfig = EngineConfig()) -> tuple[EngineConfig, ...]:
    found = {baseline.key(): baseline}
    for field in _FIELDS:
        value = getattr(baseline, field)
        for factor in (0.0, 0.5, 1.5, 2.0):
            candidate = replace(baseline, **{field: value * factor})
            found[candidate.key()] = candidate
    return tuple(found[key] for key in sorted(found, key=lambda k: (k != baseline.key(), k)))

def _outcome_matrix(scenario: Scenario, seed: int) -> tuple[list[float], ...]:
    rng = random.Random(seed ^ 0xA53F19)
    matrix = []
    for step in range(scenario.horizon):
        means = scenario.expected_rewards(step)
        matrix.append([scenario.sample_reward(arm, means[arm], rng) for arm in range(scenario.arms)])
    return tuple(matrix)

def _trial(scenario: Scenario, config: EngineConfig, outcomes: tuple[list[float], ...]) -> float:
    engine = config.build_engine()
    candidates = [Candidate(action=arm, predicted_reward=0.5) for arm in range(scenario.arms)]
    regret = 0.0
    for step, rewards in enumerate(outcomes):
        expected = scenario.expected_rewards(step)
        decision = engine.choose(scenario.name, candidates)
        reward = rewards[decision.action]
        engine.observe(scenario.name, decision.action, reward, predicted_reward=0.5)
        regret += max(expected) - expected[decision.action]
    return regret

def _mean_ci(values: list[float]) -> tuple[float, float, float]:
    """Mean and two-sided 95% Student-t interval across independent seed units."""
    if not values: raise ValueError("values must not be empty.")
    mean = statistics.fmean(values)
    if len(values) == 1: return mean, mean, mean
    degrees = len(values) - 1
    critical_values = (
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    )
    critical = critical_values[degrees - 1] if degrees <= len(critical_values) else 1.96
    se = statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - critical * se, mean + critical * se

def run_evolution(*, seeds: int = 20, horizon: int = 500,
                  baseline: EngineConfig = EngineConfig()) -> dict:
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 2:
        raise ValueError("seeds must be an integer >= 2.")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 20:
        raise ValueError("horizon must be an integer >= 20.")
    scenarios = make_scenarios(horizon)
    development, heldout = scenarios[:2], scenarios[2:]
    configs = candidate_configs(baseline)
    dev_outcomes = {(s.name, seed): _outcome_matrix(s, seed) for s in development for seed in range(seeds)}
    development_scores = []
    for config in configs:
        values = [_trial(s, config, dev_outcomes[(s.name, seed)]) for s in development for seed in range(seeds)]
        development_scores.append((statistics.fmean(values), config))
    development_scores.sort(key=lambda item: (item[0], item[1].key()))
    selected_score, selected = development_scores[0]
    test_seeds = [100000 + seed for seed in range(seeds)]
    heldout_outcomes = {(s.name, seed): _outcome_matrix(s, seed) for s in heldout for seed in test_seeds}
    scenario_results, differences_by_seed = {}, {seed: [] for seed in test_seeds}
    non_inferiority_margin = 0.02 * horizon
    all_scenarios_non_inferior = True
    for scenario in heldout:
        differences = []
        for seed in test_seeds:
            outcomes = heldout_outcomes[(scenario.name, seed)]
            base_regret = _trial(scenario, baseline, outcomes)
            candidate_regret = _trial(scenario, selected, outcomes)
            differences.append(base_regret - candidate_regret)
        mean, low, high = _mean_ci(differences)
        for seed, difference in zip(test_seeds, differences):
            differences_by_seed[seed].append(difference)
        if low < -non_inferiority_margin: all_scenarios_non_inferior = False
        scenario_results[scenario.name] = {
            "paired_seeds": len(differences), "mean_regret_improvement": mean,
            "ci95_low": low, "ci95_high": high,
            "non_inferiority_margin": non_inferiority_margin,
            "non_inferior": low >= -non_inferiority_margin,
        }
    # Seeds, not scenario-seed pairs, are the independent aggregate units.
    aggregate_differences = [statistics.fmean(differences_by_seed[seed]) for seed in test_seeds]
    aggregate_mean, aggregate_low, aggregate_high = _mean_ci(aggregate_differences)
    eligible = selected != baseline and aggregate_low > 0.0 and all_scenarios_non_inferior
    return {
        "experiment": "novara-safe-parameter-evolution-v1", "seeds_per_split": seeds,
        "horizon": horizon, "development_scenarios": [s.name for s in development],
        "heldout_scenarios": [s.name for s in heldout], "baseline_config": baseline.to_dict(),
        "candidate_count": len(configs), "selected_config": selected.to_dict(),
        "development_mean_cumulative_regret": selected_score,
        "development_ranking": [{"config": c.to_dict(), "mean_cumulative_regret": score} for score, c in development_scores],
        "heldout": {
            "per_scenario": scenario_results, "aggregate_paired_seeds": len(aggregate_differences),
            "aggregate_mean_regret_improvement": aggregate_mean,
            "aggregate_ci95_low": aggregate_low, "aggregate_ci95_high": aggregate_high,
        },
        "promotion_eligible": eligible, "requires_human_approval": True, "automatic_adoption": False,
        "gate": {
            "aggregate_ci95_lower_must_be_positive": aggregate_low > 0.0,
            "all_scenarios_must_be_non_inferior": all_scenarios_non_inferior,
            "candidate_must_differ_from_baseline": selected != baseline,
        },
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_evolution(seeds=args.seeds, horizon=args.horizon)
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

if __name__ == "__main__": main()
