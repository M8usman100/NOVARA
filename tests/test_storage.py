import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from novara import AdaptiveDecisionEngine, Candidate
from novara_storage import SQLiteExperienceStore


class SQLiteExperienceStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "novara.sqlite3"
        self.store = SQLiteExperienceStore(self.path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _decision(self, context, action):
        engine = AdaptiveDecisionEngine()
        return engine.choose(context, [Candidate(action=action, predicted_reward=0.6)])

    def test_reopen_and_replay_preserves_learning_statistics(self):
        self.store.append("level-1", "red", 0.8, predicted_reward=0.5)
        self.store.append("level-1", "red", 0.6, predicted_reward=0.7)
        self.store.append("level-1", "blue", 0.2)
        engine = SQLiteExperienceStore(self.path).load_engine()
        self.assertEqual(engine.report("level-1", "red")["count"], 2)
        self.assertAlmostEqual(engine.report("level-1", "red")["mean_reward"], 0.7)
        self.assertAlmostEqual(engine.report("level-1", "red")["prediction_bias"], 0.1)
        self.assertEqual(engine.report("level-1", "blue")["count"], 1)

    def test_record_decision_uses_original_prediction_for_feedback_replay(self):
        engine = AdaptiveDecisionEngine(
            exploration=0.0, peer_weight=0.0, novelty_weight=0.0, cost_weight=0.0
        )
        engine.observe("ctx", "a", 0.8, predicted_reward=0.4)
        self.store.append("ctx", "a", 0.8, predicted_reward=0.4)
        candidate = Candidate("a", predicted_reward=0.5)
        decision = engine.choose("ctx", [candidate])
        self.assertAlmostEqual(decision.predicted_reward, 0.9)

        decision_id = self.store.record_decision(
            "ctx", decision, predicted_reward=candidate.predicted_reward
        )
        pending = self.store.pending_decisions()
        self.assertEqual(pending[0]["decision_id"], decision_id)
        self.assertEqual(pending[0]["predicted_reward"], 0.5)

        self.store.record_feedback(decision_id, reward=0.7)
        replayed = self.store.load_engine()
        expected = AdaptiveDecisionEngine()
        expected.observe("ctx", "a", 0.8, predicted_reward=0.4)
        expected.observe("ctx", "a", 0.7, predicted_reward=0.5)
        self.assertAlmostEqual(
            replayed.report("ctx", "a")["prediction_bias"],
            expected.report("ctx", "a")["prediction_bias"],
        )

    def test_record_decision_rejects_invalid_original_prediction(self):
        decision = self._decision("ctx", "a")
        for value in (True, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    self.store.record_decision("ctx", decision, predicted_reward=value)


    def test_record_decision_persists_selection_probability(self):
        decision = self._decision("ctx", "a")
        decision_id = self.store.record_decision(
            "ctx", decision, predicted_reward=0.6, selection_probability=0.25,
        )
        pending = self.store.pending_decisions()
        self.assertEqual(pending[0]["decision_id"], decision_id)
        self.assertEqual(pending[0]["selection_probability"], 0.25)
        self.store.record_feedback(decision_id, 0.8)
        connection = sqlite3.connect(self.path)
        try:
            probability = connection.execute(
                "SELECT selection_probability FROM decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(probability, 0.25)

    def test_record_decision_rejects_invalid_selection_probability(self):
        decision = self._decision("ctx", "a")
        for value in (0.0, -0.1, 1.1, True, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                self.store.record_decision("ctx", decision, selection_probability=value)

    def test_rejects_append_that_would_make_replay_overflow(self):
        self.store.append("ctx", "action", 1e308)
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.store.append("ctx", "action", -1e308)
        self.assertEqual(self.store.count(), 1)
        self.assertEqual(
            self.store.load_engine().report("ctx", "action")["count"], 1
        )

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
                CREATE TRIGGER reject_observation BEFORE INSERT ON observations
                BEGIN SELECT RAISE(ABORT, 'test rollback'); END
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
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=write, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(self.store.count(), 80)

    def test_delayed_feedback_is_attached_to_correct_decision_out_of_order(self):
        first_id = self.store.record_decision("context-A", self._decision("context-A", "red"))
        second_id = self.store.record_decision("context-B", self._decision("context-B", "blue"))
        self.store.record_feedback(second_id, 0.2)
        self.store.record_feedback(first_id, 0.9)
        engine = self.store.load_engine()
        self.assertAlmostEqual(engine.report("context-A", "red")["mean_reward"], 0.9)
        self.assertAlmostEqual(engine.report("context-B", "blue")["mean_reward"], 0.2)
        self.assertEqual(self.store.pending_decisions(), [])

    def test_pending_decision_survives_reopen(self):
        decision_id = self.store.record_decision("ctx", self._decision("ctx", "action"))
        pending = SQLiteExperienceStore(self.path).pending_decisions()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["decision_id"], decision_id)
        self.assertEqual(pending[0]["context"], "ctx")
        self.assertEqual(pending[0]["action"], "action")

    def test_unknown_and_duplicate_feedback_are_rejected(self):
        decision_id = self.store.record_decision("ctx", self._decision("ctx", "a"))
        with self.assertRaises(KeyError):
            self.store.record_feedback("not-a-real-id", 1.0)
        self.store.record_feedback(decision_id, 0.7)
        with self.assertRaisesRegex(ValueError, "already"):
            self.store.record_feedback(decision_id, 0.8)
        self.assertEqual(self.store.count(), 1)

    def test_feedback_insert_failure_keeps_decision_pending(self):
        decision_id = self.store.record_decision("ctx", self._decision("ctx", "a"))
        connection = sqlite3.connect(self.path)
        try:
            connection.execute("""
                CREATE TRIGGER reject_feedback BEFORE INSERT ON observations
                BEGIN SELECT RAISE(ABORT, 'test feedback rollback'); END
            """)
            connection.commit()
        finally:
            connection.close()
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.record_feedback(decision_id, 1.0)
        self.assertEqual(self.store.count(), 0)
        self.assertEqual(self.store.pending_decisions()[0]["decision_id"], decision_id)

    def test_foreign_key_rejects_missing_observation(self):
        connection = self.store._connect()
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                with connection:
                    connection.execute("""
                        INSERT INTO decisions
                            (decision_id, context_json, action_json, predicted_reward,
                             selected_at, status, observation_id)
                        VALUES (?, ?, ?, ?, ?, 'observed', ?)
                    """, ("orphan", '{"type":"str","value":"ctx"}',
                          '{"type":"str","value":"action"}', 0.5, 1.0, 999))
        finally:
            connection.close()

    def test_schema_v1_is_migrated_without_losing_observations(self):
        legacy_path = Path(self.temp_dir.name) / "legacy.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.execute("""
                CREATE TABLE observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, context_json TEXT NOT NULL,
                    action_json TEXT NOT NULL, reward REAL NOT NULL,
                    predicted_reward REAL, created_at REAL NOT NULL
                )
            """)
            connection.execute(
                "INSERT INTO observations VALUES (1, ?, ?, 0.75, 0.5, 1.0)",
                ('{"type":"str","value":"ctx"}', '{"type":"str","value":"a"}'))
            connection.execute("PRAGMA user_version = 1")
            connection.commit()
        finally:
            connection.close()
        migrated = SQLiteExperienceStore(legacy_path)
        self.assertEqual(migrated.count(), 1)
        self.assertAlmostEqual(migrated.load_engine().report("ctx", "a")["mean_reward"], 0.75)
        self.assertEqual(migrated.pending_decisions(), [])


    def test_schema_v5_migration_adds_nullable_policy_state_snapshot(self):
        legacy_path = Path(self.temp_dir.name) / "legacy-v5.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.executescript("""
                CREATE TABLE observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    reward REAL NOT NULL, predicted_reward REAL, created_at REAL NOT NULL
                );
                CREATE TABLE decisions (
                    decision_id TEXT PRIMARY KEY,
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    predicted_reward REAL NOT NULL,
                    selection_probability REAL CHECK (
                        selection_probability IS NULL OR
                        (selection_probability > 0 AND selection_probability <= 1)
                    ),
                    candidate_set_json TEXT,
                    selected_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'observed')),
                    reward REAL, observation_id INTEGER UNIQUE,
                    FOREIGN KEY (observation_id) REFERENCES observations(id)
                );
                CREATE INDEX decisions_status_selected ON decisions(status, selected_at);
                CREATE TABLE pair_stats (
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    count INTEGER NOT NULL CHECK (count > 0), mean REAL NOT NULL,
                    m2 REAL NOT NULL, prediction_error_sum REAL NOT NULL,
                    prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0),
                    PRIMARY KEY (context_json, action_json)
                );
                PRAGMA user_version = 5;
            """)
            connection.execute(
                """
                INSERT INTO decisions
                    (decision_id, context_json, action_json, predicted_reward,
                     selection_probability, candidate_set_json, selected_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "pending-v5",
                    json.dumps({"type": "str", "value": "ctx"}),
                    json.dumps({"type": "str", "value": "source"}),
                    0.4, 0.25,
                    json.dumps([{
                        "action_json": json.dumps({"type": "str", "value": "source"}),
                        "predicted_reward": 0.4, "cost": 0.0,
                    }]),
                    1.0,
                ),
            )
            connection.commit()
        finally:
            connection.close()

        migrated = SQLiteExperienceStore(legacy_path)
        pending = migrated.pending_decisions()
        self.assertEqual(pending[0]["decision_id"], "pending-v5")
        self.assertIsNone(pending[0]["policy_state"])
        connection = sqlite3.connect(legacy_path)
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            columns = {row[1] for row in connection.execute("PRAGMA table_info(decisions)")}
        finally:
            connection.close()
        self.assertEqual(version, 6)
        self.assertIn("policy_state_json", columns)

    def test_schema_v5_keeps_running_stats_in_sync_with_event_log(self):
        self.store.append("ctx", "a", 0.8, predicted_reward=0.5)
        self.store.append("ctx", "a", 0.6, predicted_reward=0.7)
        connection = sqlite3.connect(self.path)
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            row = connection.execute("""
                SELECT count, mean, m2, prediction_error_sum, prediction_count
                FROM pair_stats
                WHERE context_json = ? AND action_json = ?
            """, ('{"type":"str","value":"ctx"}',
                  '{"type":"str","value":"a"}')).fetchone()
        finally:
            connection.close()
        self.assertEqual(version, 6)
        self.assertEqual(row[0], 2)
        self.assertAlmostEqual(row[1], 0.7)
        self.assertAlmostEqual(row[2], 0.02)
        self.assertAlmostEqual(row[3], 0.2)
        self.assertEqual(row[4], 2)

    def test_schema_v2_is_migrated_transactionally_and_backfilled(self):
        legacy_path = Path(self.temp_dir.name) / "legacy-v2.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.executescript("""
                CREATE TABLE observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    reward REAL NOT NULL, predicted_reward REAL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE decisions (
                    decision_id TEXT PRIMARY KEY,
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    predicted_reward REAL NOT NULL, selected_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'observed')),
                    reward REAL, observation_id INTEGER UNIQUE,
                    FOREIGN KEY (observation_id) REFERENCES observations(id)
                );
                CREATE INDEX decisions_status_selected
                    ON decisions(status, selected_at);
                PRAGMA user_version = 2;
            """)
            connection.executemany("""
                INSERT INTO observations
                    (context_json, action_json, reward, predicted_reward, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, [
                ('{"type":"str","value":"ctx"}',
                 '{"type":"str","value":"a"}', 0.8, 0.5, 1.0),
                ('{"type":"str","value":"ctx"}',
                 '{"type":"str","value":"a"}', 0.6, 0.7, 2.0),
            ])
            connection.commit()
        finally:
            connection.close()

        migrated = SQLiteExperienceStore(legacy_path)
        connection = sqlite3.connect(legacy_path)
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            stats = connection.execute(
                "SELECT count, mean, m2, prediction_error_sum, prediction_count FROM pair_stats"
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(version, 6)
        self.assertEqual(stats[0], 2)
        self.assertAlmostEqual(stats[1], 0.7)
        self.assertAlmostEqual(stats[2], 0.02)
        self.assertAlmostEqual(stats[3], 0.2)
        self.assertEqual(stats[4], 2)
        self.assertAlmostEqual(
            migrated.load_engine().report("ctx", "a")["mean_reward"], 0.7
        )


    def test_schema_v3_migration_adds_propensity_and_candidate_snapshot(self):
        legacy_path = Path(self.temp_dir.name) / "legacy-v3.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.executescript("""
                CREATE TABLE observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    reward REAL NOT NULL, predicted_reward REAL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE decisions (
                    decision_id TEXT PRIMARY KEY,
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    predicted_reward REAL NOT NULL, selected_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'observed')),
                    reward REAL, observation_id INTEGER UNIQUE,
                    FOREIGN KEY (observation_id) REFERENCES observations(id)
                );
                CREATE INDEX decisions_status_selected ON decisions(status, selected_at);
                CREATE TABLE pair_stats (
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    count INTEGER NOT NULL CHECK (count > 0), mean REAL NOT NULL,
                    m2 REAL NOT NULL, prediction_error_sum REAL NOT NULL,
                    prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0),
                    PRIMARY KEY (context_json, action_json)
                );
                INSERT INTO decisions
                    (decision_id, context_json, action_json, predicted_reward, selected_at)
                VALUES ('pending-v3', '{\"type\":\"str\",\"value\":\"ctx\"}',
                        '{\"type\":\"str\",\"value\":\"source\"}', 0.4, 1.0);
                PRAGMA user_version = 3;
            """)
            connection.commit()
        finally:
            connection.close()

        migrated = SQLiteExperienceStore(legacy_path)
        pending = migrated.pending_decisions()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["decision_id"], "pending-v3")
        self.assertIsNone(pending[0]["selection_probability"])
        connection = sqlite3.connect(legacy_path)
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            columns = {row[1] for row in connection.execute("PRAGMA table_info(decisions)")}
        finally:
            connection.close()
        self.assertEqual(version, 6)
        self.assertIn("selection_probability", columns)
        self.assertIn("candidate_set_json", columns)
        self.assertIn("policy_state_json", columns)

    def test_decision_history_can_select_latest_window_chronologically(self):
        decision_ids = []
        for index in range(3):
            decision_id = self.store.record_decision(
                f"ctx-{index}", self._decision(f"ctx-{index}", f"action-{index}"),
            )
            self.store.record_feedback(decision_id, 0.5)
            decision_ids.append(decision_id)
        connection = sqlite3.connect(self.path)
        try:
            for index, decision_id in enumerate(decision_ids, start=1):
                connection.execute(
                    "UPDATE decisions SET selected_at = ? WHERE decision_id = ?",
                    (float(index), decision_id),
                )
            connection.commit()
        finally:
            connection.close()

        latest = self.store.decision_history(limit=2, newest_first=True)
        self.assertEqual([row["selected_at"] for row in latest], [2.0, 3.0])
        self.assertEqual([row["decision_id"] for row in latest], decision_ids[1:])
        oldest = self.store.decision_history(limit=2)
        self.assertEqual([row["selected_at"] for row in oldest], [1.0, 2.0])

    def test_record_decision_persists_candidate_snapshot_and_history(self):
        engine = AdaptiveDecisionEngine(
            exploration=0.0, peer_weight=0.0, novelty_weight=0.0, cost_weight=0.0
        )
        candidates = [Candidate("a", 0.6), Candidate("b", 0.4)]
        decision = engine.choose("ctx", candidates)
        decision_id = self.store.record_decision(
            "ctx", decision, predicted_reward=0.6,
            selection_probability=0.7, candidate_set=candidates,
            policy_state={"schema_version": 1, "context_trials": 0},
        )
        pending = self.store.pending_decisions()[0]
        self.assertEqual(pending["decision_id"], decision_id)
        self.assertEqual(pending["candidate_set"], [
            {"action": "a", "predicted_reward": 0.6, "cost": 0.0},
            {"action": "b", "predicted_reward": 0.4, "cost": 0.0},
        ])
        self.assertEqual(pending["policy_state"], {"schema_version": 1, "context_trials": 0})
        self.store.record_feedback(decision_id, 0.9)
        history = self.store.decision_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["status"], "observed")
        self.assertEqual(history[0]["reward"], 0.9)
        self.assertEqual(history[0]["selection_probability"], 0.7)
        self.assertEqual(history[0]["candidate_set"], pending["candidate_set"])
        self.assertEqual(history[0]["policy_state"], pending["policy_state"])
        self.assertIsNotNone(history[0]["observed_at"])

    def test_record_decision_rejects_invalid_candidate_snapshots(self):
        decision = self._decision("ctx", "a")
        for candidates in (
            [Candidate("b", 0.5)],
            [Candidate("a", 0.5), Candidate("a", 0.4)],
            [Candidate("a", float("nan"))],
            [Candidate("a", 0.5, cost=-1.0)],
        ):
            with self.subTest(candidates=candidates), self.assertRaises((TypeError, ValueError)):
                self.store.record_decision("ctx", decision, candidate_set=candidates)

    def test_schema_v4_migration_adds_candidate_snapshot_column(self):
        legacy_path = Path(self.temp_dir.name) / "legacy-v4.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.executescript("""
                CREATE TABLE observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    reward REAL NOT NULL, predicted_reward REAL, created_at REAL NOT NULL
                );
                CREATE TABLE decisions (
                    decision_id TEXT PRIMARY KEY,
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    predicted_reward REAL NOT NULL,
                    selection_probability REAL CHECK (
                        selection_probability IS NULL OR
                        (selection_probability > 0 AND selection_probability <= 1)
                    ),
                    selected_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'observed')),
                    reward REAL, observation_id INTEGER UNIQUE,
                    FOREIGN KEY (observation_id) REFERENCES observations(id)
                );
                CREATE INDEX decisions_status_selected ON decisions(status, selected_at);
                CREATE TABLE pair_stats (
                    context_json TEXT NOT NULL, action_json TEXT NOT NULL,
                    count INTEGER NOT NULL CHECK (count > 0), mean REAL NOT NULL,
                    m2 REAL NOT NULL, prediction_error_sum REAL NOT NULL,
                    prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0),
                    PRIMARY KEY (context_json, action_json)
                );
                INSERT INTO decisions
                    (decision_id, context_json, action_json, predicted_reward,
                     selection_probability, selected_at)
                VALUES ('pending-v4', '{"type":"str","value":"ctx"}',
                        '{"type":"str","value":"source"}', 0.4, 0.25, 1.0);
                PRAGMA user_version = 4;
            """)
            connection.commit()
        finally:
            connection.close()
        migrated = SQLiteExperienceStore(legacy_path)
        pending = migrated.pending_decisions()
        self.assertEqual(pending[0]["decision_id"], "pending-v4")
        self.assertEqual(pending[0]["selection_probability"], 0.25)
        self.assertIsNone(pending[0]["candidate_set"])
        connection = sqlite3.connect(legacy_path)
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            columns = {row[1] for row in connection.execute("PRAGMA table_info(decisions)")}
        finally:
            connection.close()
        self.assertEqual(version, 6)
        self.assertIn("candidate_set_json", columns)

    def test_prediction_error_sum_overflow_does_not_write(self):
        self.store.append("ctx", "a", 1e308, predicted_reward=0.0)
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.store.append("ctx", "a", 1e308, predicted_reward=0.0)
        self.assertEqual(self.store.count(), 1)
        connection = sqlite3.connect(self.path)
        try:
            row = connection.execute(
                "SELECT count, prediction_error_sum FROM pair_stats"
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(row[0], 1)
        self.assertEqual(row[1], 1e308)


if __name__ == "__main__":
    unittest.main()
