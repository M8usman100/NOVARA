import random
import unittest

from novara_research.evolution import (
    SearchPolicyConfig,
    candidate_configurations,
    run_search_policy_evolution,
)


def _history(size=200):
    rng = random.Random(19)
    rows = []
    for index in range(size):
        action = (
            "https://a.example/item"
            if rng.random() < 0.5
            else "https://b.example/item"
        )
        rows.append({
            "context": f"query-{index}",
            "action": action,
            "reward": 1.0 if action == "https://a.example/item" else 0.0,
            "status": "observed",
            "selection_probability": 0.5,
            "selected_at": float(index + 1),
            "candidate_set": [
                {"action": "https://a.example/item", "predicted_reward": 0.5, "cost": 0.0},
                {"action": "https://b.example/item", "predicted_reward": 0.9, "cost": 5.0},
            ],
            "policy_state": {
                "schema_version": 1,
                "context_trials": 0,
                "candidate_stats": [
                    {"action": "https://a.example/item", "count": 0,
                     "mean_reward": 0.0, "prediction_bias": 0.0, "peer_lift": 0.0},
                    {"action": "https://b.example/item", "count": 0,
                     "mean_reward": 0.0, "prediction_bias": 0.0, "peer_lift": 0.0},
                ],
            },
        })
    return rows


class SearchPolicyEvolutionTests(unittest.TestCase):
    def test_candidate_generation_is_deterministic_and_keeps_support_floor(self):
        baseline = SearchPolicyConfig()
        first = candidate_configurations(baseline)
        self.assertEqual(first, candidate_configurations(baseline))
        self.assertIn(baseline, first)
        self.assertEqual(len(first), 21)
        self.assertTrue(all(item.exploration_floor == baseline.exploration_floor for item in first))

    def test_logged_evolution_uses_disjoint_chronological_holdout(self):
        report = run_search_policy_evolution(
            _history(), development_fraction=0.7,
            min_contexts_per_split=20, min_effective_sample_size=20,
            bootstrap_samples=300, seed=7,
        )
        self.assertEqual(report["development_contexts"], 140)
        self.assertEqual(report["holdout_contexts"], 60)
        self.assertEqual(report["excluded_cross_split_contexts"], 0)
        self.assertFalse(report["holdout_used_for_tuning"])
        self.assertTrue(report["requires_human_approval"])
        self.assertFalse(report["automatic_adoption"])
        self.assertNotEqual(
            report["selected_configuration"], report["baseline_configuration"],
        )
        self.assertTrue(report["promotion_eligible"])
        self.assertGreater(
            report["holdout_comparison"]["confidence_interval"][0], 0.0,
        )

    def test_crossing_context_is_excluded_from_both_splits(self):
        rows = _history(40)
        rows[0]["context"] = "repeated-query"
        extra = dict(rows[-1])
        extra["context"] = "repeated-query"
        extra["selected_at"] = 1000.0
        rows.append(extra)
        report = run_search_policy_evolution(
            rows, development_fraction=0.7,
            min_contexts_per_split=5, min_effective_sample_size=1,
            bootstrap_samples=100, seed=3,
        )
        self.assertGreaterEqual(report["excluded_cross_split_contexts"], 1)

    def test_insufficient_holdout_contexts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "too few disjoint query contexts"):
            run_search_policy_evolution(
                _history(10), min_contexts_per_split=5,
                min_effective_sample_size=0, bootstrap_samples=100,
            )

    def test_invalid_configurations_are_rejected(self):
        with self.assertRaises(ValueError):
            SearchPolicyConfig(temperature=0.0)
        with self.assertRaises(ValueError):
            SearchPolicyConfig(exploration_floor=1.1)


if __name__ == "__main__":
    unittest.main()
