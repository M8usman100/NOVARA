import unittest

from novara import AdaptiveDecisionEngine, AdaptivePolicy, Candidate


class NovaraTests(unittest.TestCase):
    def test_first_choice_is_deterministic(self):
        result = AdaptiveDecisionEngine().choose("ctx", [
            Candidate("a", 0.9), Candidate("b", 0.2),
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
        with self.assertRaisesRegex(ValueError, "No candidate"):
            AdaptiveDecisionEngine().choose(
                "ctx", [Candidate("a", 1, cost=2)], budget=1
            )

    def test_prediction_bias_calibration(self):
        engine = AdaptiveDecisionEngine(
            exploration=0, peer_weight=0, novelty_weight=0, cost_weight=0
        )
        engine.observe("ctx", "a", 0.8, predicted_reward=0.5)
        result = engine.choose("ctx", [Candidate("a", 0.5)])
        self.assertAlmostEqual(result.predicted_reward, 0.8)

    def test_peer_lift_compares_action_against_other_observed_actions(self):
        engine = AdaptiveDecisionEngine(
            exploration=0, peer_weight=1, novelty_weight=0, cost_weight=0
        )
        engine.observe("ctx", "a", 0.9)
        engine.observe("ctx", "b", 0.1)
        decision = engine.choose("ctx", [
            Candidate("a", 0.5), Candidate("b", 0.5),
        ])
        self.assertEqual(decision.action, "a")
        self.assertAlmostEqual(decision.peer_lift, 0.8)

    def test_learning_updates_statistics(self):
        engine = AdaptiveDecisionEngine()
        engine.observe("ctx", "a", 0.2)
        engine.observe("ctx", "a", 0.8)
        report = engine.report("ctx", "a")
        self.assertEqual(report["count"], 2)
        self.assertAlmostEqual(report["mean_reward"], 0.5)
        self.assertAlmostEqual(report["sample_variance"], 0.18)

    def test_duplicate_actions_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            AdaptiveDecisionEngine().choose("ctx", [
                Candidate("a", 0.1), Candidate("a", 0.2)
            ])

    def test_non_finite_values_rejected(self):
        engine = AdaptiveDecisionEngine()
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    engine.choose("ctx", [Candidate("a", value)])
                with self.assertRaises(ValueError):
                    engine.observe("ctx", "a", value)

    def test_boolean_and_complex_numeric_inputs_rejected(self):
        with self.assertRaises(TypeError):
            AdaptiveDecisionEngine(exploration=True)
        with self.assertRaises(TypeError):
            AdaptiveDecisionEngine().choose("ctx", [Candidate("a", 1 + 2j)])
        with self.assertRaises(TypeError):
            AdaptiveDecisionEngine().observe("ctx", "a", True)

    def test_negative_weights_and_cost_rejected(self):
        with self.assertRaises(ValueError):
            AdaptiveDecisionEngine(cost_weight=-1)
        with self.assertRaises(ValueError):
            AdaptiveDecisionEngine().choose("ctx", [Candidate("a", 1, -1)])

    def test_invalid_budget_rejected(self):
        engine = AdaptiveDecisionEngine()
        for budget in (-1, float("nan"), float("inf")):
            with self.subTest(budget=budget):
                with self.assertRaises(ValueError):
                    engine.choose("ctx", [Candidate("a", 1)], budget=budget)

    def test_unhashable_context_and_action_rejected(self):
        engine = AdaptiveDecisionEngine()
        with self.assertRaisesRegex(TypeError, "context"):
            engine.choose([], [Candidate("a", 1)])
        with self.assertRaisesRegex(TypeError, "context"):
            engine.observe([], "a", 1)
        with self.assertRaisesRegex(TypeError, "action"):
            engine.observe("ctx", [], 1)

    def test_unhashable_candidate_action_rejected(self):
        with self.assertRaisesRegex(TypeError, "hashable"):
            AdaptiveDecisionEngine().choose("ctx", [Candidate([], 1)])

    def test_non_candidate_input_rejected(self):
        with self.assertRaisesRegex(TypeError, "Candidate"):
            AdaptiveDecisionEngine().choose("ctx", [("a", 1)])

    def test_empty_candidates_rejected(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            AdaptiveDecisionEngine().choose("ctx", [])

    def test_generator_candidates_supported(self):
        candidates = (Candidate(str(i), i) for i in range(3))
        self.assertEqual(AdaptiveDecisionEngine().choose("ctx", candidates).action, "2")

    def test_report_of_unknown_pair_does_not_create_history(self):
        engine = AdaptiveDecisionEngine()
        self.assertEqual(engine.report("ctx", "a")["count"], 0)
        result = engine.choose("ctx", [Candidate("a", 0)])
        self.assertEqual(result.exploration, 0)
        self.assertEqual(len(engine._stats), 0)

    def test_failed_observation_does_not_partially_update_state(self):
        engine = AdaptiveDecisionEngine()
        engine.observe("ctx", "a", 1e308)
        before = engine.report("ctx", "a")
        with self.assertRaises(ValueError):
            engine.observe("ctx", "a", -1e308)
        self.assertEqual(engine.report("ctx", "a"), before)

    def test_prediction_error_overflow_rejected_without_update(self):
        engine = AdaptiveDecisionEngine()
        with self.assertRaises(ValueError):
            engine.observe("ctx", "a", 1e308, predicted_reward=-1e308)
        self.assertEqual(engine.report("ctx", "a")["count"], 0)
        self.assertEqual(len(engine._stats), 0)



    def test_policy_distribution_is_normalized_and_has_full_support(self):
        policy = AdaptivePolicy(exploration_floor=0.2)
        distribution = policy.distribution("ctx", [
            Candidate("a", 0.9), Candidate("b", 0.2), Candidate("c", 0.1),
        ])
        probabilities = [item.probability for item in distribution]
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertTrue(all(value >= 0.2 / 3 for value in probabilities))
        self.assertEqual([item.action for item in distribution], ["a", "b", "c"])

    def test_greedy_mixture_allocates_exploitation_mass_to_best_action(self):
        policy = AdaptivePolicy(
            exploration_floor=0.2, strategy="greedy_mixture"
        )
        distribution = policy.distribution("ctx", [
            Candidate("best", 0.9), Candidate("other", 0.2),
        ])
        self.assertAlmostEqual(distribution[0].probability, 0.9)
        self.assertAlmostEqual(distribution[1].probability, 0.1)

    def test_greedy_mixture_splits_exploitation_mass_across_ties(self):
        policy = AdaptivePolicy(
            exploration_floor=0.2, strategy="greedy_mixture"
        )
        distribution = policy.distribution("ctx", [
            Candidate("a", 0.5), Candidate("b", 0.5), Candidate("c", 0.1),
        ])
        self.assertAlmostEqual(distribution[0].probability, 0.2 / 3 + 0.4)
        self.assertAlmostEqual(distribution[1].probability, 0.2 / 3 + 0.4)
        self.assertAlmostEqual(distribution[2].probability, 0.2 / 3)
        self.assertAlmostEqual(sum(item.probability for item in distribution), 1.0)

    def test_policy_rejects_unknown_strategy(self):
        with self.assertRaisesRegex(ValueError, "strategy"):
            AdaptivePolicy(strategy="unknown")

    def test_policy_distribution_rejects_duplicate_actions(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            AdaptivePolicy().distribution("ctx", [
                Candidate("a", 0.5), Candidate("a", 0.4),
            ])

    def test_policy_sample_reports_selected_action_probability(self):
        import random
        selected = AdaptivePolicy(exploration_floor=0.2).sample(
            "ctx",
            [Candidate("a", 0.9), Candidate("b", 0.1)],
            rng=random.Random(7),
        )
        self.assertIn(selected.action, ("a", "b"))
        self.assertGreaterEqual(selected.probability, 0.1)
        self.assertLessEqual(selected.probability, 1.0)

    def test_policy_distribution_preserves_legacy_peer_lift_ranking(self):
        engine = AdaptiveDecisionEngine(
            exploration=0, peer_weight=100, novelty_weight=0, cost_weight=0
        )
        engine.observe("ctx", "a", 0.9)
        engine.observe("ctx", "b", 0.1)
        distribution = AdaptivePolicy(engine, exploration_floor=0.2).distribution(
            "ctx", [Candidate("a", 0.5), Candidate("b", 0.5)]
        )
        self.assertGreater(distribution[0].decision.peer_lift, 0)
        self.assertGreater(distribution[0].probability, distribution[1].probability)


    def test_policy_distribution_filters_budget_infeasible_actions(self):
        distribution = AdaptivePolicy().distribution(
            "ctx",
            [Candidate("over-budget", 1.0, cost=3), Candidate("affordable", 0.2, cost=1)],
            budget=1,
        )
        self.assertEqual(len(distribution), 1)
        self.assertEqual(distribution[0].action, "affordable")
        self.assertEqual(distribution[0].probability, 1.0)

    def test_policy_rejects_invalid_temperature_and_exploration_floor(self):
        for kwargs in (
            {"temperature": 0},
            {"temperature": float("inf")},
            {"exploration_floor": -0.1},
            {"exploration_floor": 0},
            {"exploration_floor": 1e-300},
            {"exploration_floor": 1.1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AdaptivePolicy(**kwargs)


    def test_policy_scores_match_single_action_engine_scores(self):
        engine = AdaptiveDecisionEngine()
        engine.observe("ctx", "a", 0.8, predicted_reward=0.5)
        candidates = [Candidate("a", 0.6), Candidate("b", 0.4)]
        distribution = AdaptivePolicy(engine).distribution("ctx", candidates)
        for candidate, item in zip(candidates, distribution):
            expected = engine.choose("ctx", [candidate])
            self.assertAlmostEqual(item.decision.score, expected.score)

if __name__ == "__main__":
    unittest.main()
