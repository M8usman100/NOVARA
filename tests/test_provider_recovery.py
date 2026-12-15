import tempfile
import unittest
from pathlib import Path

from novara import AdaptiveDecisionEngine, Candidate
from novara_monitor import NOVARAMonitor
from novara_storage import SQLiteExperienceStore
from examples.integration import reconcile_pending, run_once


class SimulatedProcessCrash(RuntimeError):
    pass


class DeterministicProvider:
    """Test double with durable-key semantics for one logical operation."""

    def __init__(self):
        self.results = {}
        self.actions = {}
        self.calls = []

    def execute(self, action, decision_id):
        if decision_id in self.results:
            if self.actions[decision_id] != action:
                raise ValueError("idempotency key reused for a different action")
            return self.results[decision_id]

        reward = {"safe": 0.9}[action]
        self.actions[decision_id] = action
        self.results[decision_id] = reward
        self.calls.append((action, decision_id))
        return reward

    def lookup_reward(self, decision_id):
        return self.results.get(decision_id)


class ProviderRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "provider.sqlite3"
        self.store = SQLiteExperienceStore(self.path)
        self.monitor = NOVARAMonitor(AdaptiveDecisionEngine())
        self.provider = DeterministicProvider()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_crash_after_provider_success_recovers_without_duplicate_effect(self):
        def execute_then_crash(action, decision_id):
            reward = self.provider.execute(action, decision_id)
            raise SimulatedProcessCrash("crash after external success")

        with self.assertRaisesRegex(SimulatedProcessCrash, "external success"):
            run_once(
                self.store, self.monitor, "checkout",
                [Candidate("safe", predicted_reward=0.6)],
                execute=execute_then_crash,
            )

        pending = self.store.pending_decisions()
        self.assertEqual(len(pending), 1)
        decision_id = pending[0]["decision_id"]
        self.assertEqual(self.provider.calls, [("safe", decision_id)])

        # A retry with the same durable key returns the original result.
        self.assertEqual(self.provider.execute("safe", decision_id), 0.9)
        self.assertEqual(self.provider.calls, [("safe", decision_id)])
        with self.assertRaisesRegex(ValueError, "different action"):
            self.provider.execute("different", decision_id)

        # Simulate a fresh process and recover from provider-authoritative state.
        recovered_store = SQLiteExperienceStore(self.path)
        recovered_engine = recovered_store.load_engine()
        recovered_monitor = NOVARAMonitor(recovered_engine)
        result = reconcile_pending(
            recovered_store, recovered_monitor, self.provider.lookup_reward
        )

        self.assertEqual(result, {"reconciled": [decision_id], "unresolved": []})
        self.assertEqual(recovered_store.pending_decisions(), [])
        self.assertEqual(recovered_store.count(), 1)
        self.assertEqual(
            recovered_monitor.report()["learning"]["observations"], 1
        )
        self.assertEqual(
            recovered_engine.report("checkout", "safe")["mean_reward"], 0.9
        )

        # Reconciliation is idempotent after local feedback is committed.
        again = reconcile_pending(
            recovered_store, recovered_monitor, self.provider.lookup_reward
        )
        self.assertEqual(again, {"reconciled": [], "unresolved": []})
        self.assertEqual(recovered_store.count(), 1)
        self.assertEqual(self.provider.calls, [("safe", decision_id)])

    def test_non_finite_provider_reward_is_rejected_and_stays_pending(self):
        def execute(action, decision_id):
            self.provider.execute(action, decision_id)
            raise SimulatedProcessCrash("local process stopped")

        with self.assertRaises(SimulatedProcessCrash):
            run_once(
                self.store, self.monitor, "checkout",
                [Candidate("safe", predicted_reward=0.6)], execute=execute,
            )

        decision_id = self.store.pending_decisions()[0]["decision_id"]
        with self.assertRaisesRegex(ValueError, "finite"):
            reconcile_pending(
                self.store, self.monitor, lambda key: float("nan")
            )

        self.assertEqual(self.store.pending_decisions()[0]["decision_id"], decision_id)
        self.assertEqual(self.store.count(), 0)
        self.assertEqual(self.monitor.report()["learning"]["observations"], 0)


if __name__ == "__main__":
    unittest.main()
