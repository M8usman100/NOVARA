import tempfile
import unittest
from pathlib import Path

from novara import AdaptiveDecisionEngine, Candidate
from novara_monitor import NOVARAMonitor
from novara_storage import SQLiteExperienceStore
from examples.integration import run_once


class EndToEndIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "integration.sqlite3"
        self.store = SQLiteExperienceStore(self.path)
        self.monitor = NOVARAMonitor(AdaptiveDecisionEngine())

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_selection_feedback_monitoring_and_restart_recovery(self):
        executor_calls = []

        def execute(action, idempotency_key):
            executor_calls.append((action, idempotency_key))
            return 0.85

        decision_id, decision, reward = run_once(
            self.store,
            self.monitor,
            "game-level-1",
            [Candidate("safe", predicted_reward=0.6)],
            execute=execute,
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

    def test_execution_failure_leaves_reconcilable_pending_decision(self):
        executor_keys = []

        def fail(action, idempotency_key):
            executor_keys.append(idempotency_key)
            raise RuntimeError("simulated executor failure")

        with self.assertRaisesRegex(RuntimeError, "executor failure"):
            run_once(
                self.store,
                self.monitor,
                "game-level-1",
                [Candidate("safe", predicted_reward=0.6)],
                execute=fail,
            )

        pending = self.store.pending_decisions()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["decision_id"], executor_keys[0])
        self.assertEqual(pending[0]["context"], "game-level-1")
        self.assertEqual(pending[0]["action"], "safe")
        self.assertEqual(self.store.count(), 0)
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
