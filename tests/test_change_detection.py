import tempfile
import unittest
from pathlib import Path

from benchmarks.change_detection import (
    _ArmDetector,
    ChangeDetectionNovaraPolicy,
    paired_comparisons,
    run_benchmarks,
    run_trial,
    summarize,
)
from benchmarks.runner import make_scenarios


class ChangeDetectionTests(unittest.TestCase):
    def test_detector_alarms_after_sustained_mean_shift(self):
        detector = _ArmDetector()
        alarm = False
        for _ in range(100):
            alarm = detector.update(
                0.2, delta=0.02, threshold=5.0, min_observations=20
            ) or alarm
        self.assertFalse(alarm)
        for _ in range(100):
            if detector.update(
                0.9, delta=0.02, threshold=5.0, min_observations=20
            ):
                alarm = True
                break
        self.assertTrue(alarm)

    def test_detector_does_not_alarm_on_constant_stationary_rewards(self):
        detector = _ArmDetector()
        alarms = 0
        for _ in range(500):
            alarms += detector.update(
                0.5, delta=0.02, threshold=5.0, min_observations=20
            )
        self.assertEqual(alarms, 0)

    def test_invalid_detector_parameters_rejected(self):
        with self.assertRaises(ValueError):
            ChangeDetectionNovaraPolicy(3, delta=-0.1)
        with self.assertRaises(ValueError):
            ChangeDetectionNovaraPolicy(3, threshold=0)
        with self.assertRaises(ValueError):
            ChangeDetectionNovaraPolicy(3, min_observations=1)
        with self.assertRaises(TypeError):
            ChangeDetectionNovaraPolicy(3, delta=True)
        with self.assertRaises(TypeError):
            ChangeDetectionNovaraPolicy(3, min_observations=2.5)
        with self.assertRaises(ValueError):
            ChangeDetectionNovaraPolicy(3, delta=10 ** 1000)

    def test_arm_count_and_feedback_index_validation(self):
        with self.assertRaises(TypeError):
            ChangeDetectionNovaraPolicy(True)
        with self.assertRaises(ValueError):
            ChangeDetectionNovaraPolicy(0)
        policy = ChangeDetectionNovaraPolicy(3)
        for arm in (-1, 3):
            with self.assertRaises(ValueError):
                policy.update(arm, 0.5)
        with self.assertRaises(TypeError):
            policy.update(True, 0.5)

    def test_experiment_trial_is_reproducible(self):
        scenario = make_scenarios(100)[3]
        first = run_trial(scenario, "novara_change_detection", seed=23)
        second = run_trial(scenario, "novara_change_detection", seed=23)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first["detection_count"], 0)
        self.assertGreaterEqual(first["cumulative_regret"], 0.0)

    def test_paired_comparison_uses_matched_seeds_and_sign(self):
        rows = [
            {"scenario": "s", "policy": "novara", "seed": 1, "cumulative_regret": 10.0},
            {"scenario": "s", "policy": "novara_change_detection", "seed": 1, "cumulative_regret": 12.0},
            {"scenario": "s", "policy": "novara", "seed": 2, "cumulative_regret": 20.0},
            {"scenario": "s", "policy": "novara_change_detection", "seed": 2, "cumulative_regret": 25.0},
        ]
        result = paired_comparisons(rows)[0]
        self.assertEqual(result["paired_trials"], 2)
        self.assertEqual(result["mean_regret_difference_change_minus_legacy"], 3.5)
        self.assertLess(result["ci95_low"], 3.5)
        self.assertGreater(result["ci95_high"], 3.5)

    def test_summary_includes_uncertainty_and_alarm_metrics(self):
        rows = [
            {"scenario": "s", "policy": "novara_change_detection",
             "cumulative_regret": 10.0, "detection_count": 0},
            {"scenario": "s", "policy": "novara_change_detection",
             "cumulative_regret": 12.0, "detection_count": 1},
        ]
        result = summarize(rows)[0]
        self.assertEqual(result["trials"], 2)
        self.assertEqual(result["seeds_with_detection"], 1)
        self.assertLess(result["regret_ci95_low"], 11.0)
        self.assertGreater(result["regret_ci95_high"], 11.0)

    def test_benchmark_writes_raw_summary_and_paired_csvs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "raw.csv"
            rows = run_benchmarks(2, 20, output)
            self.assertEqual(len(rows), 8 * 2 * 2)
            self.assertTrue(output.is_file())
            self.assertTrue((Path(directory) / "change-detection-summary.csv").is_file())
            self.assertTrue((Path(directory) / "change-detection-paired.csv").is_file())

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            run_trial(make_scenarios(20)[0], "unknown", seed=1)


if __name__ == "__main__":
    unittest.main()
