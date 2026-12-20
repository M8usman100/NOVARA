import random
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

from novara_evidence import SQLiteEvidenceStore
from novara_ingest import FixtureSearchProvider, SearchHit, SearchRequest, SearchResponse
from novara_research import EvidenceResearchWorkspace, SearchLearningAdapter
from novara_storage import SQLiteExperienceStore
from novara_research.off_policy import evaluate_logged_policy


class SearchLearningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.evidence_store = SQLiteEvidenceStore(Path(self.tmp.name) / "evidence.sqlite3")
        response = SearchResponse(
            "q1",
            "fixture-v1",
            "2026-12-20T10:00:00Z",
            (
                SearchHit("https://source-a.example/paper", "Causal paper", "Evidence for causal discovery."),
                SearchHit("https://source-b.example/report", "Contrary report", "A conflicting causal discovery report."),
            ),
        )
        provider = FixtureSearchProvider("fixture-v1", [response])
        self.workspace = EvidenceResearchWorkspace(provider, self.evidence_store)
        self.workspace.acquire(SearchRequest("q1", "causal discovery", limit=2))
        self.results = self.workspace.search("causal discovery", query_id="q1")
        self.experience_store = SQLiteExperienceStore(Path(self.tmp.name) / "feedback.sqlite3")

    def test_feedback_updates_engine_and_survives_restart(self):
        learner = SearchLearningAdapter(self.experience_store)
        chosen = learner.choose_evidence("causal discovery", self.results)
        self.assertGreaterEqual(chosen.predicted_relevance, 0.0)
        self.assertLessEqual(chosen.predicted_relevance, 1.0)
        self.assertGreater(chosen.selection_probability, 0.0)
        self.assertLessEqual(chosen.selection_probability, 1.0)
        pending = self.experience_store.pending_decisions()
        self.assertEqual(len(pending), 1)
        self.assertAlmostEqual(pending[0]["selection_probability"], chosen.selection_probability)
        self.assertEqual({item["action"] for item in pending[0]["candidate_set"]},
                         {result.record.source_uri for result in self.results})
        self.assertTrue(str(pending[0]["context"]).startswith("search-query:"))
        self.assertNotEqual(pending[0]["context"], "causal discovery")

        restarted = SearchLearningAdapter(self.experience_store)
        self.assertEqual(restarted.pending_feedback_count, 1)
        restarted.record_feedback(chosen.decision_id, 1.0)
        report = restarted.report("causal discovery", chosen.result.record.source_uri)
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["mean_reward"], 1.0)
        self.assertEqual(restarted.pending_feedback_count, 0)
        history = self.experience_store.decision_history()
        self.assertEqual(history[0]["status"], "observed")
        self.assertEqual(history[0]["reward"], 1.0)
        self.assertAlmostEqual(history[0]["selection_probability"], chosen.selection_probability)
        self.assertEqual(len(history[0]["candidate_set"]), 2)
        self.assertEqual(history[0]["policy_state"]["schema_version"], 1)
        self.assertEqual(
            {item["action"] for item in history[0]["policy_state"]["candidate_stats"]},
            {item["action"] for item in history[0]["candidate_set"]},
        )
        policy_state = history[0]["policy_state"]
        behavior_configuration = {
            **policy_state["engine"],
            **policy_state["policy"],
        }
        replay = evaluate_logged_policy(
            history, behavior_configuration, bootstrap_samples=100,
            min_contexts=1, min_effective_sample_size=0,
        )
        self.assertEqual(replay.valid_decisions, 1)
        self.assertAlmostEqual(replay.ips, 1.0)
        self.assertAlmostEqual(replay.snips, 1.0)

        recovered = SearchLearningAdapter(self.experience_store)
        self.assertEqual(recovered.report("causal discovery", chosen.result.record.source_uri)["count"], 1)


    def test_stochastic_selection_has_nonzero_support_and_persists_propensity(self):
        learner = SearchLearningAdapter(
            self.experience_store, exploration_floor=0.2, temperature=0.2,
        )
        chosen = learner.choose_evidence(
            "causal discovery", self.results, rng=random.Random(17),
        )
        self.assertGreaterEqual(chosen.selection_probability, 0.1)
        pending = self.experience_store.pending_decisions()
        self.assertEqual(pending[0]["selection_probability"], chosen.selection_probability)
        self.assertEqual(pending[0]["action"], chosen.result.record.source_uri)
        self.assertEqual(len(pending[0]["candidate_set"]), 2)


    def test_candidate_snapshot_limit_is_enforced_before_persisting(self):
        learner = SearchLearningAdapter(self.experience_store)
        many_results = [
            type(self.results[0])(
                replace(result.record, source_uri=f"https://source-{index}.example/paper"),
                result.score,
                result.term_scores,
            )
            for index in range(1001)
            for result in self.results[:1]
        ]
        with self.assertRaisesRegex(ValueError, "at most 1000 unique source URLs"):
            learner.choose_evidence("causal discovery", many_results)
        self.assertEqual(self.experience_store.pending_decisions(), [])

    def test_invalid_reward_does_not_consume_pending_decision(self):
        learner = SearchLearningAdapter(self.experience_store)
        chosen = learner.choose_evidence("causal discovery", self.results)
        with self.assertRaises(ValueError):
            learner.record_feedback(chosen.decision_id, 1.5)
        self.assertEqual(learner.pending_feedback_count, 1)
        self.assertEqual(self.experience_store.count(), 0)

    def test_completed_decision_cannot_receive_feedback_twice(self):
        learner = SearchLearningAdapter(self.experience_store)
        chosen = learner.choose_evidence("causal discovery", self.results)
        learner.record_feedback(chosen.decision_id, 0.0)
        with self.assertRaises(KeyError):
            learner.record_feedback(chosen.decision_id, 1.0)

    def test_duplicate_source_urls_are_collapsed_before_selection(self):
        learner = SearchLearningAdapter(self.experience_store)
        chosen = learner.choose_evidence("causal discovery", [self.results[0], self.results[0]])
        self.assertEqual(chosen.result.record.source_uri, self.results[0].record.source_uri)

    def test_empty_results_and_invalid_reward_are_rejected(self):
        learner = SearchLearningAdapter(self.experience_store)
        with self.assertRaises(ValueError):
            learner.choose_evidence("causal discovery", [])
        for reward in (-0.1, 1.1, float("nan"), True):
            with self.subTest(reward=reward), self.assertRaises((ValueError, TypeError)):
                learner.record_feedback("missing", reward)


if __name__ == "__main__":
    unittest.main()
