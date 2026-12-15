"""Optional SQLite event storage for NOVARA.

The core engine remains in-memory and dependency-free. This adapter stores
validated scalar context/action keys and observations, then rebuilds an engine
by replaying the append-only event log.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Hashable

from novara import AdaptiveDecisionEngine


_SCHEMA_VERSION = 1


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
    kind = tagged.get("type")
    if kind == "none":
        return None
    if kind == "bool":
        return bool(tagged["value"])
    if kind == "int":
        return int(tagged["value"])
    if kind == "float":
        value = float(tagged["value"])
        if not math.isfinite(value):
            raise ValueError("Stored key contains a non-finite float.")
        return value
    if kind == "str":
        return str(tagged["value"])
    raise ValueError(f"Unsupported stored key type: {kind!r}.")


class SQLiteExperienceStore:
    """Thread/process-friendly SQLite observation log.

    Each operation owns its connection. WAL and a busy timeout are enabled.
    Contexts and actions are restricted to scalar JSON-safe hashable values;
    arbitrary Python objects are deliberately not pickled.
    """

    def __init__(self, path: str | Path, *, timeout: float = 5.0) -> None:
        self.path = str(path)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number.")
        self.timeout = float(timeout)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=self.timeout)
        connection.execute(f"PRAGMA busy_timeout = {int(self.timeout * 1000)}")
        return connection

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
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS observations (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            context_json TEXT NOT NULL,
                            action_json TEXT NOT NULL,
                            reward REAL NOT NULL,
                            predicted_reward REAL,
                            created_at REAL NOT NULL
                        )
                        """
                    )
                    connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            columns = {
                row[1] for row in connection.execute(
                    "PRAGMA table_info(observations)"
                )
            }
            required = {
                "id", "context_json", "action_json", "reward",
                "predicted_reward", "created_at",
            }
            if not required.issubset(columns):
                raise RuntimeError("Database observations table has an incompatible schema.")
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
        """Atomically append one validated observation; return its event ID."""
        context_json = _encode_key(context, "context")
        action_json = _encode_key(action, "action")
        reward = AdaptiveDecisionEngine._number(reward, "reward")
        if predicted_reward is not None:
            predicted_reward = AdaptiveDecisionEngine._number(
                predicted_reward, "predicted_reward"
            )
            if not math.isfinite(reward - predicted_reward):
                raise ValueError("Prediction error must be finite.")

        import time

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
        """Replay all events, in insertion order, into a fresh engine.

        Pass an engine only when it has no prior observations. Constructor
        weights/configuration are supplied by the caller and are not persisted.
        """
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
