import random
import tempfile
import unittest
from pathlib import Path

from benchmarks.runner import (
    POLICY_FACTORIES,
    StationaryScenario,
    DriftingScenario,
    AbruptShiftScenario,
    RotatingBestScenario,
    BetaScenario,
    MixtureBetaScenario,
    make_scenarios,
    NovaraPolicy,
    DiscountedNovaraPolicy,
    paired_comparisons,
    run_benchmarks,
    run_trial,
    summarize,
)


class BenchmarkTests(unittest.TestCase):
    def test_scenarios_have_expected_bounds(self):
        scenarios = make_scenarios(100)
        self.assertIsInstance(scenarios[0], StationaryScenario)
        self.assertIsInstance(scenarios[1], DriftingScenario)
        self.assertIsInstance(scenarios[3], AbruptShiftScenario)
        self.assertIsInstance(scenarios[4], RotatingBestScenario)
        self.assertIsInstance(scenarios[6], BetaScenario)
        self.assertIsInstance(scenarios[7], MixtureBetaScenario)
        self.assertEqual(len(scenarios), 8)
        for scenario in scenarios:
            values = scenario.expected_rewards(17)
            self.assertEqual(len(values), scenario.arms)
            self.assertTrue(all(0.0 <= value <= 1.0 for value in values))

    def test_heldout_scenarios_have_expected_dynamics(self):
        scenarios = {scenario.name: scenario for scenario in make_scenarios(100)}
        abrupt = scenarios["heldout_abrupt_shift"]
        self.assertEqual(abrupt.expected_rewards(0), [0.15, 0.25, 0.40, 0.60, 0.80])
        self.assertEqual(abrupt.expected_rewards(50), [0.80, 0.60, 0.40, 0.25, 0.15])
        self.assertEqual(len(scenarios["heldout_20_arms"].expected_rewards(0)), 20)
        rotating = scenarios["heldout_rotating_best"]
        self.assertNotEqual(rotating.expected_rewards(0), rotating.expected_rewards(25))

    def test_beta_reward_scenarios_are_bounded_and_reproducible(self):
        scenarios = make_scenarios(100)
        for scenario in scenarios[-2:]:
            with self.subTest(scenario=scenario.name):
                first = random.Random(17)
                second = random.Random(17)
                samples_a = [scenario.sample_reward(2, scenario.expected_rewards(0)[2], first) for _ in range(100)]
                samples_b = [scenario.sample_reward(2, scenario.expected_rewards(0)[2], second) for _ in range(100)]
                self.assertEqual(samples_a, samples_b)
                self.assertTrue(all(0.0 <= value <= 1.0 for value in samples_a))

    def test_all_policies_run_and_return_valid_metrics(self):
        scenario = make_scenarios(50)[-1]
        for name, _ in POLICY_FACTORIES:
            with self.subTest(policy=name):
                result = run_trial(scenario, name, seed=123)
                self.assertEqual(result["policy"], name)
                self.assertEqual(result["horizon"], 50)
                self.assertGreaterEqual(result["cumulative_regret"], 0.0)
                self.assertGreaterEqual(result["cumulative_reward"], 0.0)
                self.assertLessEqual(result["cumulative_reward"], 50.0)

    def test_ablation_variants_disable_only_the_requested_component(self):
        expected = {
            "no_exploration": (0.0, 0.25, 0.1),
            "no_peer_lift": (0.8, 0.0, 0.1),
            "no_novelty": (0.8, 0.25, 0.0),
        }
        for ablation, weights in expected.items():
            with self.subTest(ablation=ablation):
                policy = NovaraPolicy(5, ablation=ablation)
                engine = policy.engine
                self.assertEqual(
                    (engine.exploration, engine.peer_weight, engine.novelty_weight),
                    weights,
                )


    def test_discounted_policy_decays_old_observations(self):
        policy = DiscountedNovaraPolicy(2, gamma=0.5)
        policy.update(0, 1.0)
        policy.update(1, 0.0)
        self.assertEqual(policy.counts, [0.5, 1.0])
        self.assertEqual(policy.reward_sums, [0.5, 0.0])

    def test_discounted_policy_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            DiscountedNovaraPolicy(2, gamma=1.0)
        with self.assertRaises(ValueError):
            DiscountedNovaraPolicy(2, peer_weight=-0.1)

    def test_discounted_policy_trial_is_reproducible(self):
        scenario = make_scenarios(100)[4]
        first = run_trial(scenario, "novara_discounted_099", seed=31)
        second = run_trial(scenario, "novara_discounted_099", seed=31)
        self.assertEqual(first, second)

    def test_trial_is_reproducible(self):
        scenario = make_scenarios(100)[1]
        self.assertEqual(
            run_trial(scenario, "novara", seed=9),
            run_trial(scenario, "novara", seed=9),
        )

    def test_summary_calculates_confidence_interval(self):
        rows = [
            {"scenario": "s", "policy": "p", "cumulative_regret": 0.0,
             "cumulative_reward": 20.0},
            {"scenario": "s", "policy": "p", "cumulative_regret": 10.0,
             "cumulative_reward": 22.0},
        ]
        result = summarize(rows)[0]
        self.assertEqual(result["trials"], 2)
        self.assertLessEqual(result["regret_ci95_low"], 11.0)
        self.assertGreaterEqual(result["regret_ci95_high"], 5.0)
        self.assertLess(result["regret_ci95_low"], 0.0)

    def test_full_run_writes_raw_and_summary_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, summary = run_benchmarks(2, 20, Path(directory))
            self.assertEqual(len(raw), 8 * 2 * len(POLICY_FACTORIES))
            self.assertEqual(len(summary), 8 * len(POLICY_FACTORIES))
            self.assertTrue((Path(directory) / "raw_results.csv").is_file())
            self.assertTrue((Path(directory) / "summary.csv").is_file())
            self.assertTrue((Path(directory) / "paired_comparisons.csv").is_file())

    def test_paired_comparisons_use_matching_seeds(self):
        rows = [
            {"scenario": "s", "policy": "novara", "seed": 1, "cumulative_regret": 8.0},
            {"scenario": "s", "policy": "baseline", "seed": 1, "cumulative_regret": 10.0},
            {"scenario": "s", "policy": "novara", "seed": 2, "cumulative_regret": 12.0},
            {"scenario": "s", "policy": "baseline", "seed": 2, "cumulative_regret": 15.0},
        ]
        result = paired_comparisons(rows)[0]
        self.assertEqual(result["paired_trials"], 2)
        self.assertEqual(result["mean_regret_difference"], -2.5)
        self.assertLess(result["ci95_low"], -2.5)
        self.assertGreater(result["ci95_high"], -2.5)

    def test_invalid_run_parameters_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                run_benchmarks(1, 10, Path(directory))
            with self.assertRaises(ValueError):
                run_benchmarks(2, 0, Path(directory))



    def test_novara_v2_trial_is_reproducible(self):
        scenario = make_scenarios(100)[1]
        first = run_trial(scenario, "novara_v2", seed=19)
        second = run_trial(scenario, "novara_v2", seed=19)
        self.assertEqual(first, second)

if __name__ == "__main__":
    unittest.main()
