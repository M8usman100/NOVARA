import unittest

from benchmarks.runner import StationaryScenario, run_trial


class LegacyRegretRegressionTests(unittest.TestCase):
    def test_legacy_novara_regret_stays_below_fixed_seed_threshold(self):
        scenario = StationaryScenario(
            "ci_stationary_regression",
            arms=5,
            horizon=2000,
            means=(0.20, 0.35, 0.50, 0.65, 0.80),
        )
        result = run_trial(scenario, "novara", seed=17)
        self.assertLess(
            result["cumulative_regret"],
            120.0,
            "Legacy NOVARA exceeded the fixed-seed stationary regret threshold.",
        )


if __name__ == "__main__":
    unittest.main()
