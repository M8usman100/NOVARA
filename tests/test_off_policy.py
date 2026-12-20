import unittest
from novara_research.off_policy import evaluate_logged_policy


def _row(context, action, reward, probability=0.5, status="observed"):
    return {
        "context": context,
        "action": action,
        "reward": reward,
        "status": status,
        "selection_probability": probability,
        "candidate_set": [
            {"action": "https://a.example/item", "predicted_reward": 0.9, "cost": 0.0},
            {"action": "https://b.example/item", "predicted_reward": 0.1, "cost": 0.0},
        ],
    }


class OffPolicyEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            _row("query-hash-1", "https://a.example/item", 1.0),
            _row("query-hash-2", "https://b.example/item", 0.0),
        ]

    def test_logged_configuration_replays_behavior_propensity(self):
        import math

        configuration = {
            "exploration": 0.0,
            "peer_weight": 0.0,
            "novelty_weight": 0.0,
            "cost_weight": 0.0,
            "temperature": 0.5,
            "exploration_floor": 0.2,
        }
        exp_a = math.exp((0.9 - 0.9) / 0.5)
        exp_b = math.exp((0.1 - 0.9) / 0.5)
        probability_a = 0.1 + 0.8 * exp_a / (exp_a + exp_b)
        row = _row("query-hash-1", "https://a.example/item", 0.7, probability=probability_a)
        row["policy_state"] = {
            "schema_version": 1,
            "context_trials": 0,
            "candidate_stats": [
                {"action": "https://a.example/item", "count": 0, "mean_reward": 0.0,
                 "prediction_bias": 0.0, "peer_lift": 0.0},
                {"action": "https://b.example/item", "count": 0, "mean_reward": 0.0,
                 "prediction_bias": 0.0, "peer_lift": 0.0},
            ],
        }
        result = evaluate_logged_policy(
            [row], configuration, bootstrap_samples=100,
            min_contexts=1, min_effective_sample_size=0,
        )
        self.assertEqual(result.target_policy, "configuration")
        self.assertAlmostEqual(result.ips, 0.7)
        self.assertAlmostEqual(result.snips, 0.7)
        self.assertAlmostEqual(result.effective_sample_size, 1.0)

    def test_configuration_without_policy_state_is_skipped(self):
        configuration = {
            "exploration": 0.8, "peer_weight": 0.25, "novelty_weight": 0.1,
            "cost_weight": 0.05, "temperature": 0.1, "exploration_floor": 0.1,
        }
        with self.assertRaisesRegex(ValueError, "no completed decisions"):
            evaluate_logged_policy(
                self.history, configuration, bootstrap_samples=100,
            )

    def test_bm25_top_ips_snips_and_effective_sample_size(self):
        result = evaluate_logged_policy(
            self.history, "bm25_top", bootstrap_samples=100,
            min_contexts=2, min_effective_sample_size=1,
        )
        self.assertEqual(result.valid_decisions, 2)
        self.assertAlmostEqual(result.ips, 1.0)
        self.assertAlmostEqual(result.snips, 1.0)
        self.assertAlmostEqual(result.effective_sample_size, 1.0)
        self.assertEqual(result.positive_weight_decisions, 1)
        self.assertAlmostEqual(result.target_support_rate, 0.5)
        self.assertLess(result.bootstrap_valid_fraction, 0.9)
        self.assertAlmostEqual(result.behavior_reward_mean, 0.5)
        self.assertAlmostEqual(result.behavior_minus_snips, -0.5)
        self.assertFalse(result.comparison_passed)
        self.assertIsNotNone(result.confidence_intervals["snips"])

    def test_uniform_target_matches_logged_uniform_behavior(self):
        result = evaluate_logged_policy(
            self.history, "uniform", bootstrap_samples=100,
            min_contexts=2, min_effective_sample_size=1,
        )
        self.assertAlmostEqual(result.ips, 0.5)
        self.assertAlmostEqual(result.snips, 0.5)
        self.assertAlmostEqual(result.effective_sample_size, 2.0)
        self.assertEqual(result.positive_weight_decisions, 2)
        self.assertEqual(result.bootstrap_valid_fraction, 1.0)

    def test_importance_weight_clipping_is_reported(self):
        result = evaluate_logged_policy(
            self.history, "bm25_top", max_weight=1.0,
            bootstrap_samples=100, min_contexts=2, min_effective_sample_size=1,
        )
        self.assertEqual(result.weight_clipped_count, 1)
        self.assertAlmostEqual(result.max_raw_importance_weight, 2.0)
        self.assertAlmostEqual(result.max_used_importance_weight, 1.0)
        self.assertAlmostEqual(result.ips, 0.5)
        self.assertFalse(result.comparison_passed)
        self.assertTrue(any("were clipped" in reason for reason in result.eligibility_reasons))

    def test_pending_and_legacy_rows_are_skipped(self):
        history = [
            _row("pending", "https://a.example/item", None, status="pending"),
            {"context": "legacy", "action": "https://a.example/item", "reward": 1.0, "status": "observed"},
            self.history[0],
        ]
        result = evaluate_logged_policy(
            history, "bm25_top", bootstrap_samples=100,
            min_contexts=1, min_effective_sample_size=0,
        )
        self.assertEqual(result.total_decisions, 3)
        self.assertEqual(result.valid_decisions, 1)
        self.assertEqual(result.skipped_pending, 1)
        self.assertEqual(result.skipped_incomplete, 1)
        self.assertEqual(result.unique_contexts, 1)
        self.assertIsNone(result.confidence_intervals["ips"])
        self.assertEqual(result.bootstrap_valid_replicates, 0)
        self.assertEqual(result.bootstrap_valid_fraction, 0.0)

    def test_selected_action_must_exist_in_snapshot(self):
        row = _row("q", "https://missing.example/item", 1.0)
        with self.assertRaisesRegex(ValueError, "absent from its candidate snapshot"):
            evaluate_logged_policy([row], "bm25_top", bootstrap_samples=100)

    def test_duplicate_candidate_actions_are_rejected(self):
        row = _row("q", "https://a.example/item", 1.0)
        row["candidate_set"].append(dict(row["candidate_set"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate actions"):
            evaluate_logged_policy([row], "uniform", bootstrap_samples=100)

    def test_invalid_reward_and_propensity_are_rejected(self):
        row = _row("q", "https://a.example/item", 1.1)
        with self.assertRaisesRegex(ValueError, "reward must be between"):
            evaluate_logged_policy([row], "bm25_top", bootstrap_samples=100)
        row = _row("q", "https://a.example/item", 1.0, probability=0.0)
        with self.assertRaisesRegex(ValueError, "selection_probability"):
            evaluate_logged_policy([row], "bm25_top", bootstrap_samples=100)

    def test_no_complete_observations_and_invalid_options_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "no completed decisions"):
            evaluate_logged_policy([{"status": "pending"}], "bm25_top", bootstrap_samples=100)
        with self.assertRaises(ValueError):
            evaluate_logged_policy(self.history, "unknown", bootstrap_samples=100)
        with self.assertRaises(ValueError):
            evaluate_logged_policy(self.history, "uniform", bootstrap_samples=10)

    def test_bootstrap_intervals_are_reproducible(self):
        first = evaluate_logged_policy(self.history, "uniform", bootstrap_samples=100, seed=17)
        second = evaluate_logged_policy(self.history, "uniform", bootstrap_samples=100, seed=17)
        self.assertEqual(first.confidence_intervals, second.confidence_intervals)

if __name__ == "__main__":
    unittest.main()
