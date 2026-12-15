import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from novara import AdaptiveDecisionEngine
from novara_storage import SQLiteExperienceStore


class SQLiteExperienceStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "novara.sqlite3"
        self.store = SQLiteExperienceStore(self.path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_reopen_and_replay_preserves_learning_statistics(self):
        self.store.append("level-1", "red", 0.8, predicted_reward=0.5)
        self.store.append("level-1", "red", 0.6, predicted_reward=0.7)
        self.store.append("level-1", "blue", 0.2)

        reopened = SQLiteExperienceStore(self.path)
        engine = reopened.load_engine()
        self.assertEqual(engine.report("level-1", "red")["count"], 2)
        self.assertAlmostEqual(engine.report("level-1", "red")["mean_reward"], 0.7)
        self.assertAlmostEqual(engine.report("level-1", "red")["prediction_bias"], 0.1)
        self.assertEqual(engine.report("level-1", "blue")["count"], 1)

    def test_scalar_key_types_round_trip(self):
        for index, key in enumerate((None, True, 42, 4.25, "ctx")):
            self.store.append(key, f"action-{index}", 1.0)
        engine = self.store.load_engine()
        for index, key in enumerate((None, True, 42, 4.25, "ctx")):
            self.assertEqual(engine.report(key, f"action-{index}")["count"], 1)

    def test_rejects_non_scalar_and_non_finite_keys(self):
        for key in (("tuple", 1), float("nan"), float("inf")):
            with self.subTest(key=key):
                with self.assertRaises((TypeError, ValueError)):
                    self.store.append(key, "action", 1.0)
        self.assertEqual(self.store.count(), 0)

    def test_rejects_invalid_observations_without_writing(self):
        with self.assertRaises(ValueError):
            self.store.append("ctx", "a", float("nan"))
        with self.assertRaises(ValueError):
            self.store.append("ctx", "a", 1.0, predicted_reward=-float("inf"))
        self.assertEqual(self.store.count(), 0)

    def test_failed_sql_transaction_rolls_back(self):
        connection = sqlite3.connect(self.path)
        try:
            connection.execute("""
                CREATE TRIGGER reject_observation
                BEFORE INSERT ON observations
                BEGIN
                    SELECT RAISE(ABORT, 'test rollback');
                END
            """)
            connection.commit()
        finally:
            connection.close()

        with self.assertRaises(sqlite3.IntegrityError):
            self.store.append("ctx", "a", 1.0)
        self.assertEqual(self.store.count(), 0)

    def test_rejects_newer_schema_version(self):
        connection = sqlite3.connect(self.path)
        try:
            connection.execute("PRAGMA user_version = 99")
            connection.commit()
        finally:
            connection.close()
        with self.assertRaisesRegex(RuntimeError, "newer"):
            SQLiteExperienceStore(self.path)

    def test_load_requires_empty_engine(self):
        engine = AdaptiveDecisionEngine()
        engine.observe("ctx", "a", 1.0)
        with self.assertRaisesRegex(ValueError, "empty history"):
            self.store.load_engine(engine=engine)

    def test_concurrent_writers_keep_all_events(self):
        errors = []

        def write(worker):
            try:
                for index in range(20):
                    self.store.append(f"ctx-{worker}", f"action-{index}", float(index))
            except Exception as exc:  # surfaced in the main test thread
                errors.append(exc)

        threads = [threading.Thread(target=write, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(self.store.count(), 80)


if __name__ == "__main__":
    unittest.main()
