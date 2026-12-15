import tempfile
import unittest
from pathlib import Path

from novara import Candidate
from benchmarks.hierarchical_transfer import (
    HierarchicalContextPolicy, make_scenarios, run_benchmarks,
)


class HierarchicalTransferTests(unittest.TestCase):
    def test_similar_contexts_share_cold_start_evidence(self):
        policy = HierarchicalContextPolicy({"source": "shared", "target": "shared"})
        policy.update("source", "high", 0.9)
        policy.update("source", "low", 0.1)
        decision = policy.choose(
            "target", [Candidate("high", 0.5), Candidate("low", 0.5)]
        )
        self.assertEqual(decision.action, "high")

    def test_unrelated_contexts_do_not_share_evidence(self):
        policy = HierarchicalContextPolicy({"source": "source", "other": "other"})
        policy.update("source", "high", 0.9)
        policy.update("source", "low", 0.1)
        decision = policy.choose(
            "other", [Candidate("low", 0.5), Candidate("high", 0.5)]
        )
        self.assertEqual(decision.action, "low")

    def test_unknown_context_rejected(self):
        policy = HierarchicalContextPolicy({"known": "group"})
        with self.assertRaises(KeyError):
            policy.choose("unknown", [Candidate("a", 0.5)])

    def test_reward_range_and_prior_strength_validation(self):
        with self.assertRaises(ValueError):
            HierarchicalContextPolicy({"a": "g"}, prior_strength=0)
        policy = HierarchicalContextPolicy({"a": "g"})
        with self.assertRaises(ValueError):
            policy.update("a", "x", 1.1)

    def test_benchmark_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            rows = run_benchmarks(2, 100, path)
            self.assertEqual(len(rows), 12)
            self.assertTrue(path.is_file())
            self.assertTrue(
                (Path(directory) / "hierarchical-transfer-paired.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
