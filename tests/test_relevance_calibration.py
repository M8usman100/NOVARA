import unittest

from novara_research.calibration import evaluate_relevance_calibration


class RelevanceCalibrationTests(unittest.TestCase):
    def test_scores_reliability_bins_and_query_clustered_interval(self):
        history = [
            {"context": "q1", "status": "observed", "predicted_reward": 0.2, "reward": 0.0},
            {"context": "q2", "status": "observed", "predicted_reward": 0.8, "reward": 1.0},
            {"context": "q3", "status": "observed", "predicted_reward": 1.0, "reward": 1.0},
            {"context": "q4", "status": "observed", "predicted_reward": 0.5, "reward": 0.0},
            {"context": "q5", "status": "pending", "predicted_reward": 0.5, "reward": None},
            {"context": "q6", "status": "observed", "predicted_reward": None, "reward": 1.0},
        ]
        result = evaluate_relevance_calibration(
            history, bins=5, bootstrap_samples=100, seed=11,
        )
        self.assertEqual(result["valid_decisions"], 4)
        self.assertEqual(result["skipped_pending"], 1)
        self.assertEqual(result["skipped_incomplete"], 1)
        self.assertAlmostEqual(result["brier_score"], 0.0825)
        self.assertAlmostEqual(result["mean_absolute_error"], 0.225)
        self.assertAlmostEqual(result["mean_normalized_score"], 0.625)
        self.assertAlmostEqual(result["observed_relevance_rate"], 0.5)
        self.assertEqual(result["bootstrap_valid_replicates"], 100)
        self.assertIsNotNone(result["brier_score_context_bootstrap_95ci"])
        self.assertEqual(result["reliability_bins"][-1]["upper_bound"], 1.0)
        again = evaluate_relevance_calibration(
            history, bins=5, bootstrap_samples=100, seed=11,
        )
        self.assertEqual(
            result["brier_score_context_bootstrap_95ci"],
            again["brier_score_context_bootstrap_95ci"],
        )

    def test_single_context_has_no_cluster_bootstrap_interval(self):
        result = evaluate_relevance_calibration([{
            "context": "q1", "status": "observed",
            "predicted_reward": 0.7, "reward": 1.0,
        }], bootstrap_samples=100)
        self.assertIsNone(result["brier_score_context_bootstrap_95ci"])
        self.assertEqual(result["unique_contexts"], 1)

    def test_rejects_invalid_predictions_rewards_and_options(self):
        for field, value in (("predicted_reward", 1.1), ("reward", -0.1),
                             ("predicted_reward", float("nan"))):
            row = {"context": "q", "status": "observed",
                   "predicted_reward": 0.5, "reward": 0.5}
            row[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                evaluate_relevance_calibration([row], bootstrap_samples=100)
        with self.assertRaises(ValueError):
            evaluate_relevance_calibration([], bins=1)
        with self.assertRaises(ValueError):
            evaluate_relevance_calibration([], bootstrap_samples=10)
        with self.assertRaises(ValueError):
            evaluate_relevance_calibration([{"status": "pending"}])


if __name__ == "__main__":
    unittest.main()
