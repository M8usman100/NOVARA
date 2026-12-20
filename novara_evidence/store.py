"""Append-only SQLite storage for provenance-aware search evidence.

External content is data, never executable instructions. This module stores evidence;
it does not fetch URLs, execute content, or assert that a source is truthful.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit, urlunsplit
import uuid
import unicodedata


_SCHEMA_VERSION = 1
_ASSESSMENT_STATUSES = {
    "unverified", "corroborated", "contradicted", "stale", "rejected"
}
_EVIDENCE_ROLES = {"supports", "contradicts"}


def _required_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or None.")
    return value.strip() or None


def _timestamp(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be an ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid ISO-8601 timestamp.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must include a timezone.")
    return parsed.astimezone(timezone.utc).isoformat()


def canonicalize_uri(uri: str) -> str:
    """Normalize an HTTP(S) URI without dropping query parameters."""
    if not isinstance(uri, str):
        raise TypeError("source_uri must be a string.")
    try:
        parts = urlsplit(uri.strip())
        scheme = parts.scheme.lower()
        if scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError
        if parts.username is not None or parts.password is not None:
            raise ValueError
        host = parts.hostname.encode("idna").decode("ascii").lower()
        port = parts.port
    except (ValueError, UnicodeError) as exc:
        raise ValueError("source_uri must be a valid HTTP(S) URI without credentials.") from exc

    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    default_port = (scheme == "http" and port == 80) or (
        scheme == "https" and port == 443
    )
    netloc = host if port is None or default_port else f"{host}:{port}"
    path = parts.path or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def _content_hash(title: str, text: str) -> str:
    payload = json.dumps(
        [unicodedata.normalize("NFC", title), unicodedata.normalize("NFC", text)],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class EvidenceRecord:
    """One captured source record; duplicate content from other sources is retained."""

    query_id: str
    source_id: str
    source_type: str
    source_uri: str
    retrieved_at: str
    title: str
    text: str
    evidence_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    parent_query_id: str | None = None
    published_at: str | None = None
    language: str | None = None
    raw_reference: str | None = None
    license: str | None = None
    usage_policy: str | None = None
    parser_version: str = "1"
    normalizer_version: str = "1"

    def normalized(self) -> "EvidenceRecord":
        return EvidenceRecord(
            evidence_id=_required_text(self.evidence_id, "evidence_id"),
            query_id=_required_text(self.query_id, "query_id"),
            parent_query_id=_optional_text(self.parent_query_id, "parent_query_id"),
            source_id=_required_text(self.source_id, "source_id"),
            source_type=_required_text(self.source_type, "source_type"),
            source_uri=canonicalize_uri(self.source_uri),
            retrieved_at=_timestamp(self.retrieved_at, "retrieved_at"),
            published_at=(
                _timestamp(self.published_at, "published_at")
                if self.published_at is not None else None
            ),
            title=_optional_text(self.title, "title") or "",
            text=_optional_text(self.text, "text") or "",
            language=_optional_text(self.language, "language"),
            raw_reference=_optional_text(self.raw_reference, "raw_reference"),
            license=_optional_text(self.license, "license"),
            usage_policy=_optional_text(self.usage_policy, "usage_policy"),
            parser_version=_required_text(self.parser_version, "parser_version"),
            normalizer_version=_required_text(
                self.normalizer_version, "normalizer_version"
            ),
        )


@dataclass(frozen=True)
class EvidenceAssessment:
    claim: str
    assessment_method: str
    status: str
    supporting_evidence_ids: tuple[str, ...] = ()
    contradicting_evidence_ids: tuple[str, ...] = ()
    confidence: float | None = None
    claim_type: str = "unspecified"
    model_or_rule_version: str = "1"
    assessed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    assessment_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def normalized(self) -> "EvidenceAssessment":
        if self.status not in _ASSESSMENT_STATUSES:
            raise ValueError(f"status must be one of {sorted(_ASSESSMENT_STATUSES)}.")
        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(
                self.confidence, (int, float)
            ):
                raise TypeError("confidence must be a number or None.")
            if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
                raise ValueError("confidence must be finite and between 0 and 1.")
        supports = tuple(_required_text(v, "supporting evidence id")
                         for v in self.supporting_evidence_ids)
        contradicts = tuple(_required_text(v, "contradicting evidence id")
                            for v in self.contradicting_evidence_ids)
        if len(set(supports)) != len(supports) or len(set(contradicts)) != len(contradicts):
            raise ValueError("Evidence IDs must not be duplicated within a role.")
        if set(supports) & set(contradicts):
            raise ValueError("An evidence record cannot support and contradict the same assessment.")
        return EvidenceAssessment(
            assessment_id=_required_text(self.assessment_id, "assessment_id"),
            claim=_required_text(self.claim, "claim"),
            claim_type=_required_text(self.claim_type, "claim_type"),
            assessment_method=_required_text(self.assessment_method, "assessment_method"),
            model_or_rule_version=_required_text(
                self.model_or_rule_version, "model_or_rule_version"
            ),
            status=self.status,
            confidence=float(self.confidence) if self.confidence is not None else None,
            supporting_evidence_ids=supports,
            contradicting_evidence_ids=contradicts,
            assessed_at=_timestamp(self.assessed_at, "assessed_at"),
        )


class SQLiteEvidenceStore:
    """Append-only evidence and assessment store, independent of decision history."""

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

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"Evidence schema {version} is newer than supported schema {_SCHEMA_VERSION}."
                )
            if version == 0:
                with connection:
                    connection.execute("""
                        CREATE TABLE evidence_records (
                            evidence_id TEXT PRIMARY KEY,
                            query_id TEXT NOT NULL,
                            parent_query_id TEXT,
                            source_id TEXT NOT NULL,
                            source_type TEXT NOT NULL,
                            source_uri TEXT NOT NULL,
                            retrieved_at TEXT NOT NULL,
                            published_at TEXT,
                            content_hash TEXT NOT NULL,
                            title TEXT NOT NULL,
                            text TEXT NOT NULL,
                            language TEXT,
                            raw_reference TEXT,
                            license TEXT,
                            usage_policy TEXT,
                            parser_version TEXT NOT NULL,
                            normalizer_version TEXT NOT NULL
                        )
                    """)
                    connection.execute(
                        "CREATE INDEX evidence_content_hash ON evidence_records(content_hash)"
                    )
                    connection.execute(
                        "CREATE INDEX evidence_query_time ON evidence_records(query_id, retrieved_at)"
                    )
                    connection.execute("""
                        CREATE TABLE evidence_assessments (
                            assessment_id TEXT PRIMARY KEY,
                            claim TEXT NOT NULL,
                            claim_type TEXT NOT NULL,
                            assessment_method TEXT NOT NULL,
                            model_or_rule_version TEXT NOT NULL,
                            status TEXT NOT NULL CHECK (
                                status IN ('unverified', 'corroborated', 'contradicted', 'stale', 'rejected')
                            ),
                            confidence REAL CHECK (
                                confidence IS NULL OR (confidence >= 0 AND confidence <= 1)
                            ),
                            assessed_at TEXT NOT NULL
                        )
                    """)
                    connection.execute("""
                        CREATE TABLE assessment_evidence (
                            assessment_id TEXT NOT NULL,
                            evidence_id TEXT NOT NULL,
                            role TEXT NOT NULL CHECK (role IN ('supports', 'contradicts')),
                            PRIMARY KEY (assessment_id, evidence_id, role),
                            FOREIGN KEY (assessment_id)
                                REFERENCES evidence_assessments(assessment_id),
                            FOREIGN KEY (evidence_id)
                                REFERENCES evidence_records(evidence_id)
                        )
                    """)
                    connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            required = {"evidence_records", "evidence_assessments", "assessment_evidence"}
            tables = {row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
            if not required.issubset(tables):
                raise RuntimeError("Evidence database is missing required tables.")
            # Enforce immutability in SQLite itself, not only through the Python API.
            for table in ("evidence_records", "evidence_assessments", "assessment_evidence"):
                for operation in ("UPDATE", "DELETE"):
                    trigger = f"immutable_{table}_{operation.lower()}"
                    connection.execute(
                        f"""CREATE TRIGGER IF NOT EXISTS {trigger}
                        BEFORE {operation} ON {table}
                        BEGIN
                            SELECT RAISE(ABORT, 'evidence store is append-only');
                        END"""
                    )
        finally:
            connection.close()

    def add_record(self, record: EvidenceRecord) -> str:
        """Append one record atomically."""
        return self.add_records((record,))[0]

    def add_records(self, records: Iterable[EvidenceRecord]) -> list[str]:
        """Append a batch in one transaction; invalid batches leave no partial rows."""
        try:
            items = list(records)
        except TypeError as exc:
            raise TypeError("records must be an iterable of EvidenceRecord objects.") from exc
        if not items:
            return []
        normalized = []
        for record in items:
            if not isinstance(record, EvidenceRecord):
                raise TypeError("every item must be an EvidenceRecord.")
            item = record.normalized()
            normalized.append((
                item.evidence_id, item.query_id, item.parent_query_id,
                item.source_id, item.source_type, item.source_uri,
                item.retrieved_at, item.published_at, _content_hash(item.title, item.text),
                item.title, item.text, item.language, item.raw_reference,
                item.license, item.usage_policy, item.parser_version,
                item.normalizer_version,
            ))
        connection = self._connect()
        try:
            with connection:
                connection.executemany("""
                    INSERT INTO evidence_records (
                        evidence_id, query_id, parent_query_id, source_id, source_type,
                        source_uri, retrieved_at, published_at, content_hash, title,
                        text, language, raw_reference, license, usage_policy,
                        parser_version, normalizer_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, normalized)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Evidence batch could not be appended: {exc}") from exc
        finally:
            connection.close()
        return [row[0] for row in normalized]

    def get_record(self, evidence_id: str) -> EvidenceRecord | None:
        connection = self._connect()
        try:
            row = connection.execute("""
                SELECT evidence_id, query_id, parent_query_id, source_id, source_type,
                       source_uri, retrieved_at, published_at, title, text, language,
                       raw_reference, license, usage_policy, parser_version, normalizer_version
                FROM evidence_records WHERE evidence_id = ?
            """, (evidence_id,)).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        return EvidenceRecord(
            evidence_id=row[0], query_id=row[1], parent_query_id=row[2],
            source_id=row[3], source_type=row[4], source_uri=row[5],
            retrieved_at=row[6], published_at=row[7], title=row[8], text=row[9],
            language=row[10], raw_reference=row[11], license=row[12],
            usage_policy=row[13], parser_version=row[14],
            normalizer_version=row[15],
        )

    def list_records(self, *, query_id: str | None = None, source_id: str | None = None, limit: int = 1000, offset: int = 0) -> list[EvidenceRecord]:
        """List immutable records in stable order for retrieval/indexing."""
        if query_id is not None: query_id = _required_text(query_id, "query_id")
        if source_id is not None: source_id = _required_text(source_id, "source_id")
        if isinstance(limit, bool) or not isinstance(limit, int): raise TypeError("limit must be an integer.")
        if not 1 <= limit <= 10000: raise ValueError("limit must be between 1 and 10000.")
        if isinstance(offset, bool) or not isinstance(offset, int): raise TypeError("offset must be an integer.")
        if offset < 0: raise ValueError("offset must be non-negative.")
        clauses, params = [], []
        if query_id is not None: clauses.append("query_id = ?"); params.append(query_id)
        if source_id is not None: clauses.append("source_id = ?"); params.append(source_id)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        connection = self._connect()
        try:
            rows = connection.execute(f"""
                SELECT evidence_id, query_id, parent_query_id, source_id, source_type,
                       source_uri, retrieved_at, published_at, title, text, language,
                       raw_reference, license, usage_policy, parser_version, normalizer_version
                FROM evidence_records{where}
                ORDER BY retrieved_at, evidence_id LIMIT ? OFFSET ?
            """, (*params, limit, offset)).fetchall()
        finally: connection.close()
        return [EvidenceRecord(
            evidence_id=row[0], query_id=row[1], parent_query_id=row[2], source_id=row[3],
            source_type=row[4], source_uri=row[5], retrieved_at=row[6], published_at=row[7],
            title=row[8], text=row[9], language=row[10], raw_reference=row[11],
            license=row[12], usage_policy=row[13], parser_version=row[14],
            normalizer_version=row[15],
        ) for row in rows]

    def find_duplicates(self, evidence_id: str) -> list[str]:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT content_hash FROM evidence_records WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown evidence_id: {evidence_id}")
            matches = connection.execute("""
                SELECT evidence_id FROM evidence_records
                WHERE content_hash = ? AND evidence_id != ?
                ORDER BY retrieved_at, evidence_id
            """, (row[0], evidence_id)).fetchall()
        finally:
            connection.close()
        return [item[0] for item in matches]

    def add_assessment(self, assessment: EvidenceAssessment) -> str:
        if not isinstance(assessment, EvidenceAssessment):
            raise TypeError("assessment must be an EvidenceAssessment.")
        item = assessment.normalized()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            evidence_ids = item.supporting_evidence_ids + item.contradicting_evidence_ids
            if evidence_ids:
                placeholders = ",".join("?" for _ in evidence_ids)
                found = {
                    row[0] for row in connection.execute(
                        f"SELECT evidence_id FROM evidence_records WHERE evidence_id IN ({placeholders})",
                        evidence_ids,
                    )
                }
                missing = set(evidence_ids) - found
                if missing:
                    raise KeyError(f"Unknown evidence IDs: {sorted(missing)}")
            connection.execute("""
                INSERT INTO evidence_assessments (
                    assessment_id, claim, claim_type, assessment_method,
                    model_or_rule_version, status, confidence, assessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item.assessment_id, item.claim, item.claim_type,
                item.assessment_method, item.model_or_rule_version,
                item.status, item.confidence, item.assessed_at,
            ))
            connection.executemany("""
                INSERT INTO assessment_evidence (assessment_id, evidence_id, role)
                VALUES (?, ?, ?)
            """, [
                (item.assessment_id, evidence_id, role)
                for role, ids in (
                    ("supports", item.supporting_evidence_ids),
                    ("contradicts", item.contradicting_evidence_ids),
                )
                for evidence_id in ids
            ])
            connection.commit()
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()
        return item.assessment_id


    def get_assessment(self, assessment_id: str) -> EvidenceAssessment | None:
        """Return an assessment with its evidence links in deterministic order."""
        connection = self._connect()
        try:
            row = connection.execute("""
                SELECT assessment_id, claim, claim_type, assessment_method,
                       model_or_rule_version, status, confidence, assessed_at
                FROM evidence_assessments WHERE assessment_id = ?
            """, (assessment_id,)).fetchone()
            if row is None:
                return None
            links = connection.execute("""
                SELECT evidence_id, role FROM assessment_evidence
                WHERE assessment_id = ?
                ORDER BY role, evidence_id
            """, (assessment_id,)).fetchall()
        finally:
            connection.close()
        supporting = tuple(evidence_id for evidence_id, role in links if role == "supports")
        contradicting = tuple(evidence_id for evidence_id, role in links if role == "contradicts")
        return EvidenceAssessment(
            assessment_id=row[0], claim=row[1], claim_type=row[2],
            assessment_method=row[3], model_or_rule_version=row[4],
            status=row[5], confidence=row[6], assessed_at=row[7],
            supporting_evidence_ids=supporting,
            contradicting_evidence_ids=contradicting,
        )

    def count(self) -> int:
        connection = self._connect()
        try:
            return int(connection.execute(
                "SELECT COUNT(*) FROM evidence_records"
            ).fetchone()[0])
        finally:
            connection.close()
