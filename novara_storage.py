"""Optional SQLite event storage for NOVARA."""
from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Hashable, Iterable

from novara import AdaptiveDecisionEngine, Candidate, Decision

_SCHEMA_VERSION = 6
_SQLITE_MAX_INTEGER = 2**63 - 1


def _encode_key(value: Hashable, name: str) -> str:
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be hashable.") from exc
    if value is None:
        tagged = {"type": "none"}
    elif isinstance(value, bool):
        tagged = {"type": "bool", "value": value}
    elif isinstance(value, int):
        tagged = {"type": "int", "value": str(value)}
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        tagged = {"type": "float", "value": value}
    elif isinstance(value, str):
        tagged = {"type": "str", "value": value}
    else:
        raise TypeError(f"{name} must be None, bool, int, finite float, or str.")
    return json.dumps(tagged, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _decode_key(payload: str) -> Hashable:
    tagged = json.loads(payload)
    if not isinstance(tagged, dict):
        raise ValueError("Stored key must be a tagged object.")
    kind = tagged.get("type")
    if kind == "none":
        return None
    if kind == "bool" and isinstance(tagged.get("value"), bool):
        return tagged["value"]
    if kind == "int":
        return int(tagged["value"])
    if kind == "float":
        value = float(tagged["value"])
        if math.isfinite(value):
            return value
        raise ValueError("Stored key contains a non-finite float.")
    if kind == "str" and isinstance(tagged.get("value"), str):
        return tagged["value"]
    raise ValueError(f"Unsupported or malformed stored key type: {kind!r}.")


def _advance_stats(
    count: int,
    mean: float,
    m2: float,
    prediction_error_sum: float,
    prediction_count: int,
    reward: float,
    predicted_reward: float | None,
) -> tuple[int, float, float, float, int]:
    """Apply the engine's Welford update without mutating persisted state."""
    if count >= _SQLITE_MAX_INTEGER:
        raise ValueError("Observation count exceeds SQLite's integer range.")
    next_count = count + 1
    delta = reward - mean
    next_mean = mean + delta / next_count
    next_m2 = m2 + delta * (reward - next_mean)
    next_error_sum = prediction_error_sum
    next_prediction_count = prediction_count
    if predicted_reward is not None:
        prediction_error = reward - predicted_reward
        if not math.isfinite(prediction_error):
            raise ValueError("Prediction error must be finite.")
        next_error_sum += prediction_error
        next_prediction_count += 1
    if not all(math.isfinite(value) for value in (
        next_mean, next_m2, next_error_sum
    )):
        raise ValueError("Observation would overflow the running statistics.")
    return (
        next_count, next_mean, next_m2,
        next_error_sum, next_prediction_count,
    )


class SQLiteExperienceStore:
    """SQLite event log with transactional per-pair running statistics."""

    def __init__(self, path: str | Path, *, timeout: float = 5.0) -> None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise TypeError("timeout must be a positive finite number.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number.")
        raw_path = str(path).strip()
        if not raw_path or raw_path == ":memory:":
            raise ValueError("Use a non-empty file-backed database path.")
        database_path = Path(raw_path).expanduser()
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(database_path)
        self.timeout = float(timeout)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=self.timeout)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {int(self.timeout * 1000)}")
        return connection

    @staticmethod
    def _create_observations(connection: sqlite3.Connection) -> None:
        connection.execute("""
            CREATE TABLE observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                context_json TEXT NOT NULL,
                action_json TEXT NOT NULL,
                reward REAL NOT NULL,
                predicted_reward REAL,
                created_at REAL NOT NULL
            )
        """)

    @staticmethod
    def _create_decisions(connection: sqlite3.Connection) -> None:
        connection.execute("""
            CREATE TABLE decisions (
                decision_id TEXT PRIMARY KEY,
                context_json TEXT NOT NULL,
                action_json TEXT NOT NULL,
                predicted_reward REAL NOT NULL,
                selection_probability REAL CHECK (
                    selection_probability IS NULL OR
                    (selection_probability > 0 AND selection_probability <= 1)
                ),
                candidate_set_json TEXT,
                policy_state_json TEXT,
                selected_at REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'observed')),
                reward REAL,
                observation_id INTEGER UNIQUE,
                FOREIGN KEY (observation_id) REFERENCES observations(id)
            )
        """)
        connection.execute(
            "CREATE INDEX decisions_status_selected ON decisions(status, selected_at)"
        )

    @staticmethod
    def _create_pair_stats(connection: sqlite3.Connection) -> None:
        connection.execute("""
            CREATE TABLE pair_stats (
                context_json TEXT NOT NULL,
                action_json TEXT NOT NULL,
                count INTEGER NOT NULL CHECK (count > 0),
                mean REAL NOT NULL,
                m2 REAL NOT NULL,
                prediction_error_sum REAL NOT NULL,
                prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0),
                PRIMARY KEY (context_json, action_json)
            )
        """)

    @staticmethod
    def _backfill_pair_stats(connection: sqlite3.Connection) -> None:
        """Build v3 aggregates in one ordered pass; the event log remains canonical."""
        rows = connection.execute("""
            SELECT context_json, action_json, reward, predicted_reward
            FROM observations ORDER BY context_json, action_json, id
        """)
        current_key = None
        state = (0, 0.0, 0.0, 0.0, 0)
        for context_json, action_json, reward, predicted_reward in rows:
            key = (context_json, action_json)
            if key != current_key:
                if current_key is not None:
                    connection.execute("""
                        INSERT INTO pair_stats
                            (context_json, action_json, count, mean, m2,
                             prediction_error_sum, prediction_count)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (*current_key, *state))
                current_key = key
                state = (0, 0.0, 0.0, 0.0, 0)
            state = _advance_stats(*state, reward, predicted_reward)
        if current_key is not None:
            connection.execute("""
                INSERT INTO pair_stats
                    (context_json, action_json, count, mean, m2,
                     prediction_error_sum, prediction_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (*current_key, *state))

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema {version} is newer than supported schema {_SCHEMA_VERSION}."
                )
            if version == 0:
                with connection:
                    self._create_observations(connection)
                    self._create_decisions(connection)
                    self._create_pair_stats(connection)
                    connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            elif version in (1, 2, 3, 4, 5):
                with connection:
                    if version == 1:
                        self._create_decisions(connection)
                    if version in (1, 2):
                        self._create_pair_stats(connection)
                        self._backfill_pair_stats(connection)
                    if version in (2, 3):
                        connection.execute("""
                            ALTER TABLE decisions ADD COLUMN selection_probability REAL
                            CHECK (selection_probability IS NULL OR
                                   (selection_probability > 0 AND selection_probability <= 1))
                        """)
                    if version in (2, 3, 4):
                        connection.execute(
                            "ALTER TABLE decisions ADD COLUMN candidate_set_json TEXT"
                        )
                    if version != 1:
                        connection.execute(
                            "ALTER TABLE decisions ADD COLUMN policy_state_json TEXT"
                        )
                    connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

            tables = {row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )}
            if not {"observations", "decisions", "pair_stats"}.issubset(tables):
                raise RuntimeError("Database is missing required NOVARA tables.")
            observation_columns = {row[1] for row in connection.execute(
                "PRAGMA table_info(observations)"
            )}
            decision_columns = {row[1] for row in connection.execute(
                "PRAGMA table_info(decisions)"
            )}
            stats_columns = {row[1] for row in connection.execute(
                "PRAGMA table_info(pair_stats)"
            )}
            if not {"id", "context_json", "action_json", "reward",
                    "predicted_reward", "created_at"}.issubset(observation_columns):
                raise RuntimeError("Database observations table has an incompatible schema.")
            if not {"decision_id", "context_json", "action_json", "predicted_reward",
                    "selection_probability", "candidate_set_json", "policy_state_json", "selected_at", "status", "reward", "observation_id"}.issubset(decision_columns):
                raise RuntimeError("Database decisions table has an incompatible schema.")
            if not {"context_json", "action_json", "count", "mean", "m2",
                    "prediction_error_sum", "prediction_count"}.issubset(stats_columns):
                raise RuntimeError("Database pair_stats table has an incompatible schema.")
        finally:
            connection.close()

    @staticmethod
    def _next_pair_stats(
        connection: sqlite3.Connection,
        context_json: str,
        action_json: str,
        reward: float,
        predicted_reward: float | None,
    ) -> tuple[int, float, float, float, int]:
        row = connection.execute("""
            SELECT count, mean, m2, prediction_error_sum, prediction_count
            FROM pair_stats WHERE context_json = ? AND action_json = ?
        """, (context_json, action_json)).fetchone()
        state = row if row is not None else (0, 0.0, 0.0, 0.0, 0)
        return _advance_stats(*state, reward, predicted_reward)

    @staticmethod
    def _write_pair_stats(
        connection: sqlite3.Connection,
        context_json: str,
        action_json: str,
        state: tuple[int, float, float, float, int],
    ) -> None:
        connection.execute("""
            INSERT INTO pair_stats
                (context_json, action_json, count, mean, m2,
                 prediction_error_sum, prediction_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(context_json, action_json) DO UPDATE SET
                count = excluded.count,
                mean = excluded.mean,
                m2 = excluded.m2,
                prediction_error_sum = excluded.prediction_error_sum,
                prediction_count = excluded.prediction_count
        """, (context_json, action_json, *state))

    def append(
        self, context: Hashable, action: Hashable, reward: float,
        *, predicted_reward: float | None = None,
    ) -> int:
        context_json = _encode_key(context, "context")
        action_json = _encode_key(action, "action")
        reward = AdaptiveDecisionEngine._number(reward, "reward")
        if predicted_reward is not None:
            predicted_reward = AdaptiveDecisionEngine._number(predicted_reward, "predicted_reward")
            if not math.isfinite(reward - predicted_reward):
                raise ValueError("Prediction error must be finite.")
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            next_stats = self._next_pair_stats(
                connection, context_json, action_json, reward, predicted_reward
            )
            cursor = connection.execute("""
                INSERT INTO observations
                    (context_json, action_json, reward, predicted_reward, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (context_json, action_json, reward, predicted_reward, time.time()))
            self._write_pair_stats(connection, context_json, action_json, next_stats)
            connection.commit()
            return int(cursor.lastrowid)
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    def record_decision(
        self,
        context: Hashable,
        decision: Decision,
        *,
        predicted_reward: float | None = None,
        selection_probability: float | None = None,
        candidate_set: Iterable[Candidate] | None = None,
        policy_state: dict[str, object] | None = None,
    ) -> str:
        """Persist a selection, propensity, candidates and sufficient policy state."""
        if not isinstance(decision, Decision):
            raise TypeError("decision must be a NOVARA Decision.")
        context_json = _encode_key(context, "context")
        action_json = _encode_key(decision.action, "action")
        prediction = decision.predicted_reward if predicted_reward is None else predicted_reward
        prediction = AdaptiveDecisionEngine._number(prediction, "predicted_reward")
        if selection_probability is not None:
            selection_probability = AdaptiveDecisionEngine._number(
                selection_probability, "selection_probability"
            )
            if not 0.0 < selection_probability <= 1.0:
                raise ValueError("selection_probability must be greater than 0 and at most 1.")

        candidate_set_json = None
        if candidate_set is not None:
            if isinstance(candidate_set, (str, bytes)):
                raise TypeError("candidate_set must be an iterable of Candidate objects.")
            candidates = list(candidate_set)
            if not candidates or len(candidates) > 1000:
                raise ValueError("candidate_set must contain between 1 and 1000 candidates.")
            seen_actions = set()
            selected_action_found = False
            snapshot = []
            for candidate in candidates:
                if not isinstance(candidate, Candidate):
                    raise TypeError("candidate_set must contain Candidate objects.")
                candidate_action_json = _encode_key(candidate.action, "candidate action")
                if candidate_action_json in seen_actions:
                    raise ValueError("candidate_set actions must be unique.")
                seen_actions.add(candidate_action_json)
                candidate_prediction = AdaptiveDecisionEngine._number(
                    candidate.predicted_reward, "candidate predicted_reward"
                )
                candidate_cost = AdaptiveDecisionEngine._number(candidate.cost, "candidate cost")
                if candidate_cost < 0:
                    raise ValueError("candidate cost must be non-negative.")
                snapshot.append({
                    "action_json": candidate_action_json,
                    "predicted_reward": candidate_prediction,
                    "cost": candidate_cost,
                })
                if candidate_action_json == action_json:
                    selected_action_found = True
            if not selected_action_found:
                raise ValueError("candidate_set must include the selected action.")
            candidate_set_json = json.dumps(
                snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )

        policy_state_json = None
        if policy_state is not None:
            if not isinstance(policy_state, dict):
                raise TypeError("policy_state must be a dictionary.")
            policy_state_json = json.dumps(
                policy_state, ensure_ascii=False, allow_nan=False,
                separators=(",", ":"),
            )

        decision_id = str(uuid.uuid4())
        connection = self._connect()
        try:
            with connection:
                connection.execute("""
                    INSERT INTO decisions
                        (decision_id, context_json, action_json, predicted_reward,
                         selection_probability, candidate_set_json, policy_state_json, selected_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (decision_id, context_json, action_json, prediction,
                      selection_probability, candidate_set_json, policy_state_json, time.time()))
        finally:
            connection.close()
        return decision_id

    def record_feedback(self, decision_id: str, reward: float) -> int:
        if not isinstance(decision_id, str) or not decision_id:
            raise ValueError("decision_id must be a non-empty string.")
        reward = AdaptiveDecisionEngine._number(reward, "reward")
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("""
                SELECT context_json, action_json, predicted_reward, status
                FROM decisions WHERE decision_id = ?
            """, (decision_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown decision_id: {decision_id}")
            context_json, action_json, predicted_reward, status = row
            if status != "pending":
                raise ValueError(f"Decision {decision_id} has already received feedback.")
            next_stats = self._next_pair_stats(
                connection, context_json, action_json, reward, predicted_reward
            )
            cursor = connection.execute("""
                INSERT INTO observations
                    (context_json, action_json, reward, predicted_reward, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (context_json, action_json, reward, predicted_reward, time.time()))
            observation_id = int(cursor.lastrowid)
            self._write_pair_stats(connection, context_json, action_json, next_stats)
            updated = connection.execute("""
                UPDATE decisions SET status = 'observed', reward = ?, observation_id = ?
                WHERE decision_id = ? AND status = 'pending'
            """, (reward, observation_id, decision_id))
            if updated.rowcount != 1:
                raise RuntimeError("Decision feedback state changed unexpectedly.")
            connection.commit()
            return observation_id
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _decode_candidate_set(candidate_set_json: str | None) -> list[dict[str, object]] | None:
        if candidate_set_json is None:
            return None
        try:
            payload = json.loads(candidate_set_json)
            if not isinstance(payload, list) or not 1 <= len(payload) <= 1000:
                raise ValueError
            result = []
            seen_actions = set()
            for item in payload:
                if not isinstance(item, dict):
                    raise ValueError
                action = _decode_key(item["action_json"])
                action_json = _encode_key(action, "candidate action")
                if action_json in seen_actions:
                    raise ValueError
                seen_actions.add(action_json)
                prediction = AdaptiveDecisionEngine._number(
                    item["predicted_reward"], "candidate predicted_reward"
                )
                cost = AdaptiveDecisionEngine._number(item["cost"], "candidate cost")
                if cost < 0:
                    raise ValueError
                result.append({
                    "action": action,
                    "predicted_reward": prediction,
                    "cost": cost,
                })
            return result
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError("Stored candidate-set snapshot is invalid.") from exc

    def pending_decisions(self, *, limit: int = 100) -> list[dict[str, object]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        connection = self._connect()
        try:
            rows = connection.execute("""
                SELECT decision_id, context_json, action_json, predicted_reward,
                       selection_probability, candidate_set_json, policy_state_json, selected_at
                FROM decisions WHERE status = 'pending'
                ORDER BY selected_at, decision_id LIMIT ?
            """, (limit,)).fetchall()
        finally:
            connection.close()
        return [{
            "decision_id": decision_id,
            "context": _decode_key(context_json),
            "action": _decode_key(action_json),
            "predicted_reward": predicted_reward,
            "selection_probability": selection_probability,
            "candidate_set": self._decode_candidate_set(candidate_set_json),
            "policy_state": json.loads(policy_state_json) if policy_state_json else None,
            "selected_at": selected_at,
        } for decision_id, context_json, action_json, predicted_reward,
              selection_probability, candidate_set_json, policy_state_json, selected_at in rows]

    def decision_history(
        self, *, limit: int = 10_000, offset: int = 0,
        newest_first: bool = False,
    ) -> list[dict[str, object]]:
        """Return decisions with outcomes, propensities and candidate snapshots.

        Set newest_first to select the most recent bounded window. Returned rows
        remain in chronological order within that window.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100_000:
            raise ValueError("limit must be between 1 and 100000.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")
        if not isinstance(newest_first, bool):
            raise TypeError("newest_first must be a boolean.")
        order = "DESC" if newest_first else "ASC"
        connection = self._connect()
        try:
            rows = connection.execute(f"""
                SELECT d.decision_id, d.context_json, d.action_json, d.predicted_reward,
                       d.selection_probability, d.candidate_set_json, d.policy_state_json, d.selected_at,
                       d.status, d.reward, o.created_at
                FROM decisions AS d
                LEFT JOIN observations AS o ON o.id = d.observation_id
                ORDER BY d.selected_at {order}, d.decision_id {order}
                LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()
        finally:
            connection.close()
        if newest_first:
            rows.reverse()
        return [{
            "decision_id": decision_id,
            "context": _decode_key(context_json),
            "action": _decode_key(action_json),
            "predicted_reward": predicted_reward,
            "selection_probability": selection_probability,
            "candidate_set": self._decode_candidate_set(candidate_set_json),
            "policy_state": json.loads(policy_state_json) if policy_state_json else None,
            "selected_at": selected_at,
            "status": status,
            "reward": reward,
            "observed_at": observed_at,
        } for (decision_id, context_json, action_json, predicted_reward,
               selection_probability, candidate_set_json, policy_state_json, selected_at,
               status, reward, observed_at) in rows]

    def count(self) -> int:
        connection = self._connect()
        try:
            return int(connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0])
        finally:
            connection.close()

    def load_engine(
        self, *, engine: AdaptiveDecisionEngine | None = None
    ) -> AdaptiveDecisionEngine:
        result = engine if engine is not None else AdaptiveDecisionEngine()
        if result._stats or result._context_trials:
            raise ValueError("load_engine requires an engine with empty history.")
        connection = self._connect()
        try:
            cursor = connection.execute("""
                SELECT context_json, action_json, reward, predicted_reward
                FROM observations ORDER BY id
            """)
            for context_json, action_json, reward, predicted_reward in cursor:
                result.observe(
                    _decode_key(context_json), _decode_key(action_json), reward,
                    predicted_reward=predicted_reward,
                )
        finally:
            connection.close()
        return result
