import tempfile
import unittest
from pathlib import Path

from novara_evidence import (
    EvidenceAssessment,
    EvidenceRecord,
    SQLiteEvidenceStore,
    canonicalize_uri,
)


class EvidenceStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.store = SQLiteEvidenceStore(Path(self.tempdir.name) / "evidence.sqlite3")

    def record(self, **overrides):
        values = dict(
            query_id="q-1",
            source_id="provider-a",
            source_type="search-api",
            source_uri="HTTPS://Example.COM:443/article?id=7#section",
            retrieved_at="2026-12-17T10:00:00+05:00",
            published_at="2026-12-16T08:00:00Z",
            title="A reported claim",
            text="The source text is untrusted evidence.",
        )
        values.update(overrides)
        return EvidenceRecord(**values)

    def test_append_and_round_trip_preserve_provenance(self):
        evidence_id = self.store.add_record(self.record())
        stored = self.store.get_record(evidence_id)
        self.assertEqual(stored.source_uri, "https://example.com/article?id=7")
        self.assertEqual(stored.retrieved_at, "2026-12-17T05:00:00+00:00")
        self.assertEqual(stored.source_id, "provider-a")
        self.assertEqual(stored.text, "The source text is untrusted evidence.")

    def test_duplicate_content_from_different_sources_is_preserved_and_linkable(self):
        first = self.store.add_record(self.record())
        second = self.store.add_record(self.record(
            source_id="provider-b",
            source_uri="https://mirror.example/article",
        ))
        self.assertNotEqual(first, second)
        self.assertEqual(self.store.count(), 2)
        self.assertEqual(self.store.find_duplicates(first), [second])

    def test_duplicate_evidence_id_is_rejected_without_overwrite(self):
        record = self.record(evidence_id="fixed-id")
        self.store.add_record(record)
        with self.assertRaises(ValueError):
            self.store.add_record(self.record(evidence_id="fixed-id", text="changed"))
        self.assertEqual(self.store.get_record("fixed-id").text, record.text)

    def test_unknown_evidence_id_raises_for_duplicate_lookup(self):
        with self.assertRaises(KeyError):
            self.store.find_duplicates("missing")

    def test_assessment_preserves_support_and_contradiction_links(self):
        support = self.store.add_record(self.record())
        contradiction = self.store.add_record(self.record(
            source_id="provider-b", text="An independent conflicting report."
        ))
        assessment = EvidenceAssessment(
            claim="The reported event occurred.",
            claim_type="event",
            assessment_method="manual-review",
            status="contradicted",
            confidence=0.6,
            supporting_evidence_ids=(support,),
            contradicting_evidence_ids=(contradiction,),
        )
        assessment_id = self.store.add_assessment(assessment)
        self.assertTrue(assessment_id)
        stored = self.store.get_assessment(assessment_id)
        self.assertEqual(stored.supporting_evidence_ids, (support,))
        self.assertEqual(stored.contradicting_evidence_ids, (contradiction,))
        self.assertEqual(stored.claim, assessment.claim)

    def test_assessment_rejects_unknown_evidence_and_rolls_back(self):
        assessment = EvidenceAssessment(
            claim="Claim", assessment_method="rule-v1", status="unverified",
            supporting_evidence_ids=("missing",),
        )
        with self.assertRaises(KeyError):
            self.store.add_assessment(assessment)

    def test_assessment_rejects_confidence_out_of_range(self):
        assessment = EvidenceAssessment(
            claim="Claim", assessment_method="rule-v1", status="unverified",
            confidence=1.1,
        )
        with self.assertRaises(ValueError):
            self.store.add_assessment(assessment)

    def test_assessment_rejects_same_record_in_both_roles(self):
        assessment = EvidenceAssessment(
            claim="Claim", assessment_method="rule-v1", status="unverified",
            supporting_evidence_ids=("same",),
            contradicting_evidence_ids=("same",),
        )
        with self.assertRaises(ValueError):
            assessment.normalized()

    def test_uri_rejects_non_http_and_credentials(self):
        for uri in ("file:///etc/passwd", "https://user:pass@example.com/x"):
            with self.subTest(uri=uri), self.assertRaises(ValueError):
                canonicalize_uri(uri)

    def test_uri_removes_fragment_and_default_port(self):
        self.assertEqual(
            canonicalize_uri("HTTP://Example.COM:80/a#b"),
            "http://example.com/a",
        )

    def test_timestamp_requires_timezone(self):
        with self.assertRaises(ValueError):
            self.store.add_record(self.record(retrieved_at="2026-12-17T10:00:00"))

    def test_sqlite_rejects_direct_updates_and_deletes(self):
        import sqlite3
        evidence_id = self.store.add_record(self.record())
        connection = sqlite3.connect(self.store.path)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "UPDATE evidence_records SET text = 'tampered' WHERE evidence_id = ?",
                    (evidence_id,),
                )
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "DELETE FROM evidence_records WHERE evidence_id = ?",
                    (evidence_id,),
                )
        finally:
            connection.close()
        self.assertEqual(self.store.get_record(evidence_id).text, self.record().text)

    def test_assessment_and_links_are_immutable(self):
        import sqlite3
        evidence_id = self.store.add_record(self.record())
        assessment_id = self.store.add_assessment(EvidenceAssessment(
            claim="Claim", assessment_method="manual", status="unverified",
            supporting_evidence_ids=(evidence_id,),
        ))
        connection = sqlite3.connect(self.store.path)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "UPDATE evidence_assessments SET status = 'rejected' WHERE assessment_id = ?",
                    (assessment_id,),
                )
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "DELETE FROM assessment_evidence WHERE assessment_id = ?",
                    (assessment_id,),
                )
        finally:
            connection.close()

    def test_memory_database_is_rejected_explicitly(self):
        with self.assertRaisesRegex(ValueError, "file-backed"):
            SQLiteEvidenceStore(":memory:")

    def test_store_rejects_newer_schema(self):
        path = Path(self.tempdir.name) / "future.sqlite3"
        import sqlite3
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA user_version = 999")
        connection.close()
        with self.assertRaises(RuntimeError):
            SQLiteEvidenceStore(path)


if __name__ == "__main__":
    unittest.main()
