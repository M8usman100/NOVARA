import unittest

from novara import AdaptiveDecisionEngine, Candidate


class NovaraTests(unittest.TestCase):
    def test_first_choice_is_deterministic(self):
        engine = AdaptiveDecisionEngine()
        result = engine.choose("ctx", [
            Candidate("a", 0.9),
            Candidate("b", 0.2),
        ])
        self.assertEqual(result.action, "a")

    def test_budget_excludes_expensive_actions(self):
        engine = AdaptiveDecisionEngine(cost_weight=0)
        result = engine.choose("ctx", [
            Candidate("expensive", 10, cost=5),
            Candidate("cheap", 0.1, cost=1),
        ], budget=1)
        self.assertEqual(result.action, "cheap")

    def test_no_feasible_action_raises(self):
        engine = AdaptiveDecisionEngine()
        with self.assertRaises(ValueError):
            engine.choose("ctx", [Candidate("a", 1, cost=2)], budget=1)

    def test_prediction_bias_calibration(self):
        engine = AdaptiveDecisionEngine(exploration=0, peer_weight=0, novelty_weight=0, cost_weight=0)
        engine.observe("ctx", "a", 0.8, predicted_reward=0.5)
        result = engine.choose("ctx", [Candidate("a", 0.5)])
        self.assertAlmostEqual(result.predicted_reward, 0.8)

    def test_learning_updates_statistics(self):
        engine = AdaptiveDecisionEngine()
        engine.observe("ctx", "a", 0.2)
        engine.observe("ctx", "a", 0.8)
        report = engine.report("ctx", "a")
        self.assertEqual(report["count"], 2)
        self.assertAlmostEqual(report["mean_reward"], 0.5)
        self.assertAlmostEqual(report["sample_variance"], 0.18)

    def test_duplicate_actions_rejected(self):
        with self.assertRaises(ValueError):
            AdaptiveDecisionEngine().choose("ctx", [
                Candidate("a", 0.1), Candidate("a", 0.2)
            ])

    def test_invalid_numbers_rejected(self):
        with self.assertRaises(ValueError):
            AdaptiveDecisionEngine().choose("ctx", [Candidate("a", float("nan"))])
        with self.assertRaises(ValueError):
            AdaptiveDecisionEngine().observe("ctx", "a", float("inf"))

    def test_empty_candidates_rejected(self):
        with self.assertRaises(ValueError):
            AdaptiveDecisionEngine().choose("ctx", [])


if __name__ == "__main__":
    unittest.main()
