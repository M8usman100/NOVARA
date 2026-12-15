import tempfile
import unittest
from pathlib import Path

from novara import AdaptiveDecisionEngine, Candidate
from novara_monitor import NOVARAMonitor
from novara_storage import SQLiteExperienceStore
from examples.integration import reconcile_pending, run_once


class EndToEndIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "integration.sqlite3"
        self.store = SQLiteExperienceStore(self.path)
        self.monitor = NOVARAMonitor(AdaptiveDecisionEngine())

    def tearDown(self):
        self.temp_dir.cleanup()

    def _leave_pending(self):
        def fail(action, idempotency_key):
            raise RuntimeError("simulated executor interruption")
        with self.assertRaisesRegex(RuntimeError, "executor interruption"):
            run_once(
                self.store, self.monitor, "game-level-1",
                [Candidate("safe", predicted_reward=0.6)], execute=fail,
            )
        return self.store.pending_decisions()[0]["decision_id"]

    def test_selection_feedback_monitoring_and_restart_recovery(self):
        executor_calls = []
        def execute(action, idempotency_key):
            executor_calls.append((action, idempotency_key))
            return 0.85
        decision_id, decision, reward = run_once(
            self.store, self.monitor, "game-level-1",
            [Candidate("safe", predicted_reward=0.6)], execute=execute,
        )
        self.assertEqual(decision.action, "safe")
        self.assertEqual(reward, 0.85)
        self.assertEqual(executor_calls, [("safe", decision_id)])
        self.assertEqual(self.store.count(), 1)
        self.assertEqual(self.store.pending_decisions(), [])
        self.assertEqual(self.monitor.report()["learning"]["observations"], 1)
        recovered = SQLiteExperienceStore(self.path).load_engine()
        stats = recovered.report("game-level-1", "safe")
        self.assertEqual(stats["count"], 1)
        self.assertAlmostEqual(stats["mean_reward"], 0.85)

    def test_confirmed_pending_operation_is_reconciled_once(self):
        decision_id = self._leave_pending()
        result = reconcile_pending(
            self.store, self.monitor, lambda key: 0.9 if key == decision_id else None
        )
        self.assertEqual(result, {"reconciled": [decision_id], "unresolved": []})
        self.assertEqual(self.store.count(), 1)
        self.assertEqual(self.store.pending_decisions(), [])
        self.assertEqual(self.monitor.report()["learning"]["observations"], 1)
        self.assertEqual(
            reconcile_pending(self.store, self.monitor, lambda key: 0.9),
            {"reconciled": [], "unresolved": []},
        )
        self.assertEqual(self.store.count(), 1)

    def test_unknown_external_status_stays_pending(self):
        decision_id = self._leave_pending()
        result = reconcile_pending(self.store, self.monitor, lambda key: None)
        self.assertEqual(result, {"reconciled": [], "unresolved": [decision_id]})
        self.assertEqual(self.store.count(), 0)
        self.assertEqual(self.store.pending_decisions()[0]["decision_id"], decision_id)
        self.assertEqual(self.monitor.report()["learning"]["observations"], 0)

    def test_candidate_iterable_is_materialized_once(self):
        calls = []
        def candidates():
            calls.append("iterated")
            yield Candidate("safe", predicted_reward=0.6)
        run_once(
            self.store, self.monitor, "ctx", candidates(),
            execute=lambda action, idempotency_key: 0.5,
        )
        self.assertEqual(calls, ["iterated"])


if __name__ == "__main__":
    unittest.main()
