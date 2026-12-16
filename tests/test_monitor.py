import unittest

from novara import AdaptiveDecisionEngine, Candidate
from novara_monitor import NOVARAMonitor


class NOVARAMonitorTests(unittest.TestCase):
    def test_monitor_delegates_and_records_decision_and_reward(self):
        monitor = NOVARAMonitor(AdaptiveDecisionEngine(), history_limit=2)
        decision = monitor.choose("ctx", [Candidate("a", 0.7)])
        monitor.observe("ctx", decision.action, 0.9, predicted_reward=0.7)
        report = monitor.report()
        self.assertEqual(report["health"], "ok")
        self.assertEqual(report["learning"]["observations"], 1)
        self.assertAlmostEqual(report["learning"]["mean_reward"], 0.9)
        self.assertAlmostEqual(report["learning"]["mean_prediction_error"], 0.2)
        self.assertEqual(report["decision_history"][0]["action"], "a")
        self.assertEqual(report["reward_history"][0]["reward"], 0.9)
        self.assertGreaterEqual(report["operations"]["choose"]["count"], 1)
        self.assertGreaterEqual(report["operations"]["observe"]["count"], 1)

    def test_history_is_bounded_but_totals_are_cumulative(self):
        monitor = NOVARAMonitor(history_limit=2)
        for value in range(4):
            decision = monitor.choose("ctx", [Candidate(str(value), 0.5)])
            monitor.observe("ctx", decision.action, float(value))
        report = monitor.report()
        self.assertEqual(len(report["decision_history"]), 2)
        self.assertEqual(len(report["reward_history"]), 2)
        self.assertEqual(report["learning"]["observations"], 4)
        self.assertEqual(report["operations"]["choose"]["count"], 4)

    def test_opposite_sign_rewards_do_not_overflow_monitor_mean(self):
        monitor = NOVARAMonitor()
        monitor.observe("ctx", "positive", 1e308)
        monitor.observe("ctx", "negative", -1e308)
        self.assertEqual(monitor.report()["learning"]["mean_reward"], 0.0)
        self.assertEqual(monitor.engine.report("ctx", "positive")["mean_reward"], 1e308)
        self.assertEqual(monitor.engine.report("ctx", "negative")["mean_reward"], -1e308)

    def test_opposite_sign_prediction_errors_do_not_overflow_monitor_mean(self):
        monitor = NOVARAMonitor()
        monitor.observe("ctx", "positive", 1e308, predicted_reward=0.0)
        monitor.observe("ctx", "negative", -1e308, predicted_reward=0.0)
        self.assertEqual(
            monitor.report()["learning"]["mean_prediction_error"], 0.0
        )

    def test_failed_operation_is_counted_and_reraised(self):
        monitor = NOVARAMonitor()
        with self.assertRaises(ValueError):
            monitor.choose("ctx", [])
        report = monitor.report()
        self.assertEqual(report["health"], "degraded")
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["operations"]["choose"]["count"], 1)

    def test_invalid_observation_is_counted_as_failed_operation(self):
        monitor = NOVARAMonitor()
        with self.assertRaises(ValueError):
            monitor.observe("ctx", "a", float("nan"))
        report = monitor.report()
        self.assertEqual(report["health"], "degraded")
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["operations"]["observe"]["count"], 1)
        self.assertEqual(report["learning"]["observations"], 0)
        self.assertEqual(report["reward_history"], ())

    def test_report_is_read_only(self):
        monitor = NOVARAMonitor()
        monitor.observe("ctx", "a", 0.5)
        before = monitor.report()
        monitor.report()
        self.assertEqual(before, monitor.report())
        self.assertEqual(monitor.engine.report("ctx", "a")["count"], 1)

    def test_history_limit_validation(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    NOVARAMonitor(history_limit=value)


if __name__ == "__main__":
    unittest.main()
