import random
import tempfile
import unittest
from pathlib import Path

from benchmarks.local_reset import (
    _ArmCusum, VarianceAwareLocalResetPolicy, run_benchmarks, run_trial,
)
from benchmarks.runner import make_scenarios


class LocalResetTests(unittest.TestCase):
    def test_stationary_stochastic_rewards_do_not_trigger_false_alarm(self):
        detector = _ArmCusum()
        rng = random.Random(17)
        alarms = sum(
            detector.update(float(rng.random() < 0.5), delta=0.05,
                            threshold=18.0, min_observations=30)
            for _ in range(2000)
        )
        self.assertEqual(alarms, 0)

    def test_sustained_shift_is_detected(self):
        detector = _ArmCusum()
        for _ in range(100):
            self.assertFalse(detector.update(
                0.2, delta=0.05, threshold=18.0, min_observations=30
            ))
        alarms = [
            detector.update(0.8, delta=0.05, threshold=18.0,
                            min_observations=30)
            for _ in range(100)
        ]
        self.assertIn(True, alarms)

    def test_arm_local_reset_preserves_other_arm_statistics(self):
        policy = VarianceAwareLocalResetPolicy(3, threshold=0.1, min_observations=2)
        policy.engine.observe(policy.context, 1, 0.4, predicted_reward=0.5)
        policy.engine.observe(policy.context, 2, 0.6, predicted_reward=0.5)
        policy.update(0, 0.0)
        policy.update(0, 1.0)
        self.assertEqual(policy.engine.report(policy.context, 1)["count"], 1)
        self.assertEqual(policy.engine.report(policy.context, 2)["count"], 1)
        self.assertEqual(policy.engine.report(policy.context, 0)["count"], 1)

    def test_rewards_must_be_bounded(self):
        policy = VarianceAwareLocalResetPolicy(2)
        with self.assertRaises(ValueError):
            policy.update(0, 1.1)

    def test_invalid_arm_count_and_index(self):
        with self.assertRaises(TypeError):
            VarianceAwareLocalResetPolicy(True)
        with self.assertRaises(ValueError):
            VarianceAwareLocalResetPolicy(0)
        policy = VarianceAwareLocalResetPolicy(2)
        with self.assertRaises(ValueError):
            policy.update(2, 0.5)

    def test_trial_is_reproducible(self):
        scenario = make_scenarios(100)[0]
        self.assertEqual(
            run_trial(scenario, "novara_local_reset", 42),
            run_trial(scenario, "novara_local_reset", 42),
        )

    def test_benchmark_writes_all_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "raw.csv"
            rows = run_benchmarks(2, 20, output)
            self.assertEqual(len(rows), 32)
            self.assertTrue(output.is_file())
            self.assertTrue((Path(directory) / "local-reset-summary.csv").is_file())
            self.assertTrue((Path(directory) / "local-reset-paired.csv").is_file())


if __name__ == "__main__":
    unittest.main()
