import random
import tempfile
import unittest
from pathlib import Path

from benchmarks.context_local_reset import (
    ContextLocalReset, _Cusum, make_scenarios, run_benchmarks, run_trial,
)


class ContextLocalResetTests(unittest.TestCase):
    def test_stationary_noise_does_not_alarm(self):
        total_alarms = 0
        for seed in range(100):
            detector = _Cusum()
            rng = random.Random(seed)
            alarms = 0
            for _ in range(2000):
                reward = float(rng.random() < 0.5)
                if detector.update(
                    reward, delta=0.05, threshold=22.0, min_observations=30,
                ):
                    alarms += 1
                    detector = _Cusum(count=1, mean=reward)
            total_alarms += alarms
        self.assertLessEqual(total_alarms, 1)

    def test_sustained_change_is_detected(self):
        detector = _Cusum()
        for _ in range(100):
            detector.update(0.2, delta=0.05, threshold=18.0, min_observations=30)
        self.assertTrue(any(detector.update(
            0.8, delta=0.05, threshold=18.0, min_observations=30
        ) for _ in range(100)))

    def test_context_reset_does_not_touch_other_context(self):
        policy = ContextLocalReset(2, threshold=0.1, min_observations=2)
        policy.engine.observe("new", 0, 0.4)
        policy.engine.observe("returning", 0, 0.6)
        policy.update("new", 0, 0.0)
        policy.update("new", 0, 1.0)
        self.assertEqual(policy.engine.report("new", 0)["count"], 1)
        self.assertEqual(policy.engine.report("returning", 0)["count"], 1)

    def test_rewards_are_bounded_and_arm_validated(self):
        policy = ContextLocalReset(2)
        with self.assertRaises(ValueError):
            policy.update("new", 0, 1.1)
        with self.assertRaises(ValueError):
            policy.update("new", 2, 0.5)

    def test_reproducible(self):
        scenario = make_scenarios(200)[1]
        self.assertEqual(
            run_trial(scenario, "context_local_reset", 9, 200),
            run_trial(scenario, "context_local_reset", 9, 200),
        )

    def test_benchmark_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "context.csv"
            rows = run_benchmarks(2, 100, path)
            self.assertEqual(len(rows), 12)
            self.assertTrue(path.is_file())
            self.assertTrue((Path(directory) / "context-local-reset-paired.csv").is_file())


if __name__ == "__main__":
    unittest.main()
