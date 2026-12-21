import contextlib
import io
import json
import random
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from novara_ingest import FixtureSearchProvider, SearchHit, SearchResponse
from novara_evidence import EvidenceAssessment, EvidenceRecord, SQLiteEvidenceStore
from novara import AdaptiveDecisionEngine, AdaptivePolicy, Candidate
from novara_storage import SQLiteExperienceStore
from novara_research.cli import main

class ResearchCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = str(Path(self.tmp.name) / "novara.sqlite3")
        self.learning_db = str(Path(self.tmp.name) / "learning.sqlite3")

    def run_cli(self, args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(args)
        return code, json.loads(output.getvalue()) if output.getvalue().strip() else None

    def add_fixture_evidence(self):
        response = SearchResponse("q-cli", "fixture-v1", "2026-12-20T10:00:00Z", (
            SearchHit("https://example.org/a", "Causal paper", "causal discovery evidence"),
            SearchHit("https://example.net/b", "Related report", "related causal research report"),
        ))
        provider = FixtureSearchProvider("fixture-v1", [response])
        with patch("novara_research.cli.BraveSearchProvider", return_value=provider):
            return self.run_cli(["search", "causal discovery", "--db", self.db, "--query-id", "q-cli"])

    def test_search_persists_and_returns_provenance(self):
        code, result = self.add_fixture_evidence()
        self.assertEqual(code, 0)
        self.assertEqual(result["stored_count"], 2)
        self.assertEqual(result["results"][0]["source_uri"], "https://example.org/a")



    def test_search_context_ingests_fixture_and_returns_query_provenance(self):
        response = SearchResponse("q-context", "fixture-context", "2026-12-20T10:00:00Z", (
            SearchHit("https://example.org/context", "Context paper", "Extracted causal evidence."),
        ))
        provider = FixtureSearchProvider("fixture-context", [response])
        with patch("novara_research.cli.BraveLLMContextProvider", return_value=provider):
            code, result = self.run_cli([
                "search-context", "causal discovery", "--db", self.db,
                "--query-id", "q-context",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(result["search_mode"], "llm-context")
        self.assertEqual(result["query_id"], "q-context")
        self.assertEqual(result["stored_count"], 1)
        self.assertEqual(result["results"][0]["source_uri"], "https://example.org/context")

    def test_search_context_requires_api_key_without_network(self):
        errors = io.StringIO()
        with patch.dict("os.environ", {}, clear=True), contextlib.redirect_stderr(errors):
            code, result = self.run_cli(["search-context", "causal discovery", "--db", self.db])
        self.assertEqual(code, 2)
        self.assertIsNone(result)
        self.assertIn("BRAVE_API_KEY", errors.getvalue())

    def test_retrieve_lists_stored_results(self):
        self.add_fixture_evidence()
        code, result = self.run_cli(["retrieve", "causal discovery", "--db", self.db])
        self.assertEqual(code, 0)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["results"][0]["query_id"], "q-cli")

    def test_claim_review_round_trip(self):
        _, search = self.add_fixture_evidence()
        evidence_id = search["results"][0]["evidence_id"]
        code, saved = self.run_cli(["review", "Claim", "--db", self.db, "--method", "manual", "--status", "contradicted", "--supports", evidence_id])
        self.assertEqual(code, 0)
        code, loaded = self.run_cli(["show-review", saved["assessment_id"], "--db", self.db])
        self.assertEqual(code, 0)
        self.assertEqual(loaded["supporting_evidence_ids"], [evidence_id])

    def test_select_feedback_and_report_persist_across_processes(self):
        self.add_fixture_evidence()
        code, selected = self.run_cli([
            "select", "causal discovery", "--db", self.db,
            "--learning-db", self.learning_db, "--query-id", "q-cli",
        ])
        self.assertEqual(code, 0)
        self.assertGreater(selected["selection_probability"], 0.0)
        code, pending = self.run_cli(["pending", "--learning-db", self.learning_db])
        self.assertEqual(code, 0)
        self.assertEqual(pending["count"], 1)
        self.assertEqual(pending["decisions"][0]["selection_probability"], selected["selection_probability"])
        code, feedback = self.run_cli([
            "feedback", selected["decision_id"], "0.9", "--learning-db", self.learning_db,
        ])
        self.assertEqual(code, 0)
        self.assertEqual(feedback["reward"], 0.9)
        code, pending = self.run_cli(["pending", "--learning-db", self.learning_db])
        self.assertEqual(code, 0)
        self.assertEqual(pending["count"], 0)
        code, report = self.run_cli([
            "learning-report", "causal discovery", selected["source_uri"],
            "--learning-db", self.learning_db,
        ])
        self.assertEqual(code, 0)
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["mean_reward"], 0.9)


    def test_select_limit_is_capped_to_candidate_snapshot_bound(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            code = main(["select", "query", "--limit", "1001", "--db", self.db,
                         "--learning-db", self.learning_db])
        self.assertEqual(code, 2)
        self.assertIn("select limit must be between 1 and 1000", errors.getvalue())


    def test_off_policy_cli_reads_candidate_snapshots_and_propensities(self):
        store = SQLiteExperienceStore(self.learning_db)
        candidates = [
            Candidate("https://a.example/item", 0.9),
            Candidate("https://b.example/item", 0.1),
        ]
        for index in range(12):
            context = f"query-context-{index}"
            selected = AdaptivePolicy(AdaptiveDecisionEngine()).sample(
                context, candidates, rng=random.Random(index),
            )
            decision_id = store.record_decision(
                context, selected.decision, selection_probability=selected.probability,
                candidate_set=candidates,
                policy_state={
                    "schema_version": 1, "context_trials": 0,
                    "candidate_stats": [
                        {"action": candidate.action, "count": 0, "mean_reward": 0.0,
                         "prediction_bias": 0.0, "peer_lift": 0.0}
                        for candidate in candidates
                    ],
                },
            )
            store.record_feedback(decision_id, 1.0)
        code, result = self.run_cli([
            "off-policy", "--learning-db", self.learning_db,
            "--bootstrap-samples", "100", "--min-ess", "1",
        ])
        self.assertEqual(code, 0)
        self.assertEqual(result["decision_count"], 12)
        self.assertEqual(result["estimates"]["bm25_top"]["valid_decisions"], 12)
        self.assertEqual(result["estimates"]["uniform"]["unique_contexts"], 12)
        configuration = {
            "exploration": 0.8, "peer_weight": 0.25, "novelty_weight": 0.1,
            "cost_weight": 0.05, "temperature": 0.1, "exploration_floor": 0.1,
        }
        code, configured = self.run_cli([
            "off-policy", "--learning-db", self.learning_db,
            "--bootstrap-samples", "100", "--min-ess", "1",
            "--configuration-json", json.dumps(configuration),
        ])
        self.assertEqual(code, 0)
        self.assertEqual(configured["estimates"]["configuration"]["valid_decisions"], 12)

    def test_calibration_report_cli_uses_observed_relevance_feedback(self):
        store = SQLiteExperienceStore(self.learning_db)
        for index, (prediction, reward) in enumerate(((0.2, 0.0), (0.8, 1.0))):
            decision = Candidate(f"https://source-{index}.example/item", prediction)
            engine = AdaptiveDecisionEngine(
                exploration=0.0, peer_weight=0.0,
                novelty_weight=0.0, cost_weight=0.0,
            )
            selected = engine.choose(f"query-{index}", [decision])
            decision_id = store.record_decision(
                f"query-{index}", selected, predicted_reward=prediction,
            )
            store.record_feedback(decision_id, reward)
        code, report = self.run_cli([
            "calibration-report", "--learning-db", self.learning_db,
            "--bins", "5", "--bootstrap-samples", "100",
        ])
        self.assertEqual(code, 0)
        self.assertEqual(report["experiment"], "novara-relevance-calibration-v1")
        self.assertEqual(report["valid_decisions"], 2)
        self.assertAlmostEqual(report["brier_score"], 0.04)
        self.assertEqual(report["unique_contexts"], 2)

    def test_evolve_search_cli_emits_non_adopting_holdout_proposal(self):
        store = SQLiteExperienceStore(self.learning_db)
        candidates = [
            Candidate("https://a.example/item", 0.5, 0.0),
            Candidate("https://b.example/item", 0.9, 5.0),
        ]
        behavior = AdaptivePolicy(
            AdaptiveDecisionEngine(
                exploration=0.0, peer_weight=0.0,
                novelty_weight=0.0, cost_weight=0.0,
            ),
            exploration_floor=1.0,
        )
        for index in range(80):
            context = f"query-{index}"
            selected = behavior.sample(
                context, candidates, rng=random.Random(index),
            )
            policy_state = {
                "schema_version": 1,
                "context_trials": 0,
                "candidate_stats": [
                    {"action": candidate.action, "count": 0,
                     "mean_reward": 0.0, "prediction_bias": 0.0,
                     "peer_lift": 0.0}
                    for candidate in candidates
                ],
            }
            decision_id = store.record_decision(
                context, selected.decision,
                selection_probability=selected.probability,
                candidate_set=candidates, policy_state=policy_state,
            )
            store.record_feedback(
                decision_id,
                1.0 if selected.action == "https://a.example/item" else 0.0,
            )
        connection = sqlite3.connect(self.learning_db)
        try:
            for index, row in enumerate(store.decision_history(), start=1):
                connection.execute(
                    "UPDATE decisions SET selected_at = ? WHERE decision_id = ?",
                    (float(index), row["decision_id"]),
                )
            connection.commit()
        finally:
            connection.close()

        code, result = self.run_cli([
            "evolve-search", "--learning-db", self.learning_db,
            "--limit", "100", "--min-contexts", "10", "--min-ess", "5",
            "--bootstrap-samples", "100", "--seed", "7",
        ])
        self.assertEqual(code, 0)
        self.assertEqual(result["experiment"], "novara-search-feedback-policy-evolution-v1")
        self.assertEqual(result["development_contexts"], 56)
        self.assertEqual(result["holdout_contexts"], 24)
        self.assertFalse(result["automatic_adoption"])
        self.assertTrue(result["requires_human_approval"])

    def test_consensus_cli_reports_target_and_donor_evidence_separately(self):
        store = SQLiteEvidenceStore(self.db)
        target_ids = [
            store.add_record(EvidenceRecord(
                query_id="target-q", source_id="fixture", source_type="web",
                source_uri=f"https://target-{i}.example/item",
                retrieved_at="2026-12-20T10:00:00Z",
                title=f"Target {i}", text=f"Target evidence {i}",
            ))
            for i in range(2)
        ]
        donor_ids = [
            store.add_record(EvidenceRecord(
                query_id=f"donor-q-{i}", source_id="fixture", source_type="web",
                source_uri=f"https://donor-{i}.example/item",
                retrieved_at="2026-12-20T10:00:00Z",
                title=f"Donor {i}", text=f"Donor evidence {i}",
            ))
            for i in range(2)
        ]
        assessment_id = store.add_assessment(EvidenceAssessment(
            claim="Target claim", assessment_method="manual", status="unverified",
            supporting_evidence_ids=tuple(target_ids + donor_ids),
        ))
        code, result = self.run_cli([
            "consensus", assessment_id, "--target-query-id", "target-q",
            "--db", self.db,
        ])
        self.assertEqual(code, 0)
        self.assertEqual(result["target_status"], "supports")
        self.assertEqual(result["donor_status"], "supports")
        self.assertTrue(result["donor_corroboration_eligible"])

    def test_provider_failure_is_reported_without_traceback(self):
        errors = io.StringIO()
        with patch("novara_research.cli.BraveSearchProvider", side_effect=ValueError("missing API key")), contextlib.redirect_stderr(errors):
            code = main(["search", "query", "--db", self.db])
        self.assertEqual(code, 2)
        self.assertIn("missing API key", errors.getvalue())

if __name__ == "__main__":
    unittest.main()
