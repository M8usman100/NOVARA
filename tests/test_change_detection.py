import unittest

from benchmarks.change_detection import (
    _ArmDetector,
    ChangeDetectionNovaraPolicy,
    run_trial,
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

    def test_experiment_trial_is_reproducible(self):
        scenario = make_scenarios(100)[3]
        first = run_trial(scenario, "novara_change_detection", seed=23)
        second = run_trial(scenario, "novara_change_detection", seed=23)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first["detection_count"], 0)
        self.assertGreaterEqual(first["cumulative_regret"], 0.0)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            run_trial(make_scenarios(20)[0], "unknown", seed=1)


if __name__ == "__main__":
    unittest.main()
