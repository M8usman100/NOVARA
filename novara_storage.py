"""Optional SQLite event storage for NOVARA.

The core engine remains in-memory and dependency-free. This adapter stores
validated scalar context/action keys, selected decisions, and observed rewards.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Hashable

from novara import AdaptiveDecisionEngine, Decision


_SCHEMA_VERSION = 2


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
        raise TypeError(
            f"{name} must be None, bool, int, finite float, or str for SQLite storage."
        )
    return json.dumps(tagged, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _decode_key(payload: str) -> Hashable:
    tagged = json.loads(payload)
    if not isinstance(tagged, dict):
        raise ValueError("Stored key must be a tagged object.")
    kind = tagged.get("type")
    if kind == "none":
        return None
    if kind == "bool":
        value = tagged.get("value")
        if not isinstance(value, bool):
            raise ValueError("Stored boolean key is malformed.")
        return value
    if kind == "int":
        return int(tagged["value"])
    if kind == "float":
        value = float(tagged["value"])
        if not math.isfinite(value):
            raise ValueError("Stored key contains a non-finite float.")
        return value
    if kind == "str":
        value = tagged.get("value")
        if not isinstance(value, str):
            raise ValueError("Stored string key is malformed.")
        return value
    raise ValueError(f"Unsupported stored key type: {kind!r}.")


class SQLiteExperienceStore:
    """SQLite event log with delayed-feedback association.

    Each operation owns its connection. WAL and a busy timeout support local
    concurrent writers. Core-engine thread safety is not implied.
    """

    def __init__(self, path: str | Path, *, timeout: float = 5.0) -> None:
        self.path = str(path)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number.")
        self.timeout = float(timeout)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=self.timeout)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {int(self.timeout * 1000)}")
        return connection

    @staticmethod
    def _create_observations(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                context_json TEXT NOT NULL,
                action_json TEXT NOT NULL,
                reward REAL NOT NULL,
                predicted_reward REAL,
                created_at REAL NOT NULL
            )
            """
        )

    @staticmethod
    def _create_decisions(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE decisions (
                decision_id TEXT PRIMARY KEY,
                context_json TEXT NOT NULL,
                action_json TEXT NOT NULL,
                predicted_reward REAL NOT NULL,
                selected_at REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'observed')),
                reward REAL,
                observation_id INTEGER UNIQUE,
                FOREIGN KEY (observation_id) REFERENCES observations(id)
            )
            """
        )
        connection.execute(
            "CREATE INDEX decisions_status_selected ON decisions(status, selected_at)"
        )

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema {version} is newer than supported schema "
                    f"{_SCHEMA_VERSION}."
                )
            if version == 0:
                with connection:
                    self._create_observations(connection)
                    self._create_decisions(connection)
                    connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            elif version == 1:
                with connection:
                    self._create_decisions(connection)
                    connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

            required_tables = {"observations", "decisions"}
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            if not required_tables.issubset(tables):
                raise RuntimeError("Database is missing required NOVARA tables.")
            observation_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(observations)")
            }
            required_observation_columns = {
                "id", "context_json", "action_json", "reward",
                "predicted_reward", "created_at",
            }
            decision_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(decisions)")
            }
            required_decision_columns = {
                "decision_id", "context_json", "action_json", "predicted_reward",
                "selected_at", "status", "reward", "observation_id",
            }
            if not required_observation_columns.issubset(observation_columns):
                raise RuntimeError("Database observations table has an incompatible schema.")
            if not required_decision_columns.issubset(decision_columns):
                raise RuntimeError("Database decisions table has an incompatible schema.")
        finally:
            connection.close()

    def append(
        self,
        context: Hashable,
        action: Hashable,
        reward: float,
        *,
        predicted_reward: float | None = None,
    ) -> int:
        """Append an observation without a decision ID (legacy/manual feedback)."""
        context_json = _encode_key(context, "context")
        action_json = _encode_key(action, "action")
        reward = AdaptiveDecisionEngine._number(reward, "reward")
        if predicted_reward is not None:
            predicted_reward = AdaptiveDecisionEngine._number(
                predicted_reward, "predicted_reward"
            )
            if not math.isfinite(reward - predicted_reward):
                raise ValueError("Prediction error must be finite.")

        connection = self._connect()
        try:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT INTO observations
                        (context_json, action_json, reward, predicted_reward, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (context_json, action_json, reward, predicted_reward, time.time()),
                )
                return int(cursor.lastrowid)
        finally:
            connection.close()

    def record_decision(self, context: Hashable, decision: Decision) -> str:
        """Persist the selected action and its prediction; return a unique ID."""
        if not isinstance(decision, Decision):
            raise TypeError("decision must be a Decision returned by the NOVARA engine.")
        context_json = _encode_key(context, "context")
        action_json = _encode_key(decision.action, "action")
        predicted_reward = AdaptiveDecisionEngine._number(
            decision.predicted_reward, "predicted_reward"
        )
        decision_id = str(uuid.uuid4())

        connection = self._connect()
        try:
            with connection:
                connection.execute(
                    """
                    INSERT INTO decisions
                        (decision_id, context_json, action_json, predicted_reward, selected_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (decision_id, context_json, action_json, predicted_reward, time.time()),
                )
        finally:
            connection.close()
        return decision_id

    def record_feedback(self, decision_id: str, reward: float) -> int:
        """Attach one delayed reward to its decision, atomically and exactly once."""
        if not isinstance(decision_id, str) or not decision_id:
            raise ValueError("decision_id must be a non-empty string.")
        reward = AdaptiveDecisionEngine._number(reward, "reward")

        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT context_json, action_json, predicted_reward, status
                FROM decisions WHERE decision_id = ?
                """,
                (decision_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown decision_id: {decision_id}")
            context_json, action_json, predicted_reward, status = row
            if status != "pending":
                raise ValueError(f"Decision {decision_id} has already received feedback.")
            if not math.isfinite(reward - predicted_reward):
                raise ValueError("Prediction error must be finite.")

            cursor = connection.execute(
                """
                INSERT INTO observations
                    (context_json, action_json, reward, predicted_reward, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (context_json, action_json, reward, predicted_reward, time.time()),
            )
            observation_id = int(cursor.lastrowid)
            updated = connection.execute(
                """
                UPDATE decisions
                SET status = 'observed', reward = ?, observation_id = ?
                WHERE decision_id = ? AND status = 'pending'
                """,
                (reward, observation_id, decision_id),
            )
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

    def pending_decisions(self, *, limit: int = 100) -> list[dict[str, object]]:
        """List pending decisions oldest first, without mutating the database."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT decision_id, context_json, action_json, predicted_reward, selected_at
                FROM decisions WHERE status = 'pending'
                ORDER BY selected_at, decision_id LIMIT ?
                """,
                (limit,),
            ).fetchall()
        finally:
            connection.close()
        return [
            {
                "decision_id": decision_id,
                "context": _decode_key(context_json),
                "action": _decode_key(action_json),
                "predicted_reward": predicted_reward,
                "selected_at": selected_at,
            }
            for decision_id, context_json, action_json, predicted_reward, selected_at in rows
        ]

    def count(self) -> int:
        connection = self._connect()
        try:
            return int(connection.execute(
                "SELECT COUNT(*) FROM observations"
            ).fetchone()[0])
        finally:
            connection.close()

    def load_engine(
        self, *, engine: AdaptiveDecisionEngine | None = None
    ) -> AdaptiveDecisionEngine:
        """Replay observed feedback in insertion order into an empty engine."""
        result = engine if engine is not None else AdaptiveDecisionEngine()
        if result._stats or result._context_trials:
            raise ValueError("load_engine requires an engine with empty history.")

        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT context_json, action_json, reward, predicted_reward
                FROM observations ORDER BY id
                """
            ).fetchall()
        finally:
            connection.close()

        for context_json, action_json, reward, predicted_reward in rows:
            result.observe(
                _decode_key(context_json),
                _decode_key(action_json),
                reward,
                predicted_reward=predicted_reward,
            )
        return result
