import tempfile
import unittest
from pathlib import Path

from novara_evidence import (
    EvidenceAssessment,
    EvidenceRecord,
    SQLiteEvidenceStore,
    audit_assessment_consensus,
)


class EvidenceConsensusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SQLiteEvidenceStore(Path(self.tmp.name) / "evidence.sqlite3")

    def add(self, query, host, title, text):
        return self.store.add_record(EvidenceRecord(
            query_id=query,
            source_id="fixture",
            source_type="web",
            source_uri=f"https://{host}/article",
            retrieved_at="2026-12-20T10:00:00Z",
            title=title,
            text=text,
        ))

    def assess(self, supports, contradicts=()):
        assessment = EvidenceAssessment(
            claim="Claim under review",
            assessment_method="human-review-v1",
            status="unverified",
            supporting_evidence_ids=tuple(supports),
            contradicting_evidence_ids=tuple(contradicts),
        )
        return self.store.add_assessment(assessment)

    def test_target_contradiction_vetoes_large_donor_majority(self):
        target_bad = self.add("target-q", "target.example", "Local report", "Claim is false.")
        donor_ids = [
            self.add(f"donor-{i}", f"donor{i}.example", f"Report {i}", f"Donor support {i}.")
            for i in range(5)
        ]
        assessment_id = self.assess(donor_ids, [target_bad])
        report = audit_assessment_consensus(
            self.store, assessment_id, "target-q", min_target_sources=1,
        )
        self.assertEqual(report.target_status, "contradicts")
        self.assertEqual(report.donor_status, "supports")
        self.assertFalse(report.donor_corroboration_eligible)
        self.assertIn("target-local evidence contradicts", " ".join(report.reasons))

    def test_duplicate_syndication_does_not_count_as_independent_consensus(self):
        target_ids = [
            self.add("target-q", "target-a.example", "Local A", "Target support A."),
            self.add("target-q", "target-b.example", "Local B", "Target support B."),
        ]
        donor_ids = [
            self.add(f"donor-{i}", f"donor{i}.example", "Syndicated report", "Same copied report.")
            for i in range(4)
        ]
        assessment_id = self.assess(target_ids + donor_ids)
        report = audit_assessment_consensus(self.store, assessment_id, "target-q")
        self.assertEqual(report.target_status, "supports")
        self.assertEqual(report.donor_support_records, 4)
        self.assertEqual(report.donor_support_units, 1)
        self.assertTrue(report.donor_support_concentrated)
        self.assertFalse(report.donor_corroboration_eligible)

    def test_donor_copy_of_target_content_is_not_secondary_corroboration(self):
        target_id = self.add("target-q", "target.example", "Original title", "Same underlying report text.")
        donor_id = self.add("donor-q", "donor.example", "Republished title", "Same underlying report text.")
        assessment_id = self.assess([target_id, donor_id])
        report = audit_assessment_consensus(
            self.store, assessment_id, "target-q", min_target_sources=1,
        )
        self.assertEqual(report.target_status, "supports")
        self.assertEqual(report.donor_support_overlapping_target_clusters, 1)
        self.assertEqual(report.donor_support_units, 0)
        self.assertFalse(report.donor_corroboration_eligible)

    def test_multiple_distinct_articles_from_one_host_count_as_one_unit(self):
        target_ids = [
            self.add("target-q", "single.example", "Article A", "Unique target text A."),
            self.add("target-q", "single.example", "Article B", "Unique target text B."),
        ]
        donor_ids = [
            self.add(f"donor-{i}", f"donor{i}.example", f"Donor {i}", f"Donor evidence {i}.")
            for i in range(2)
        ]
        assessment_id = self.assess(target_ids + donor_ids)
        report = audit_assessment_consensus(self.store, assessment_id, "target-q")
        self.assertEqual(report.target_support_records, 2)
        self.assertEqual(report.target_support_hosts, 1)
        self.assertEqual(report.target_support_content_clusters, 2)
        self.assertEqual(report.target_support_units, 1)
        self.assertEqual(report.target_status, "insufficient")
        self.assertFalse(report.donor_corroboration_eligible)

    def test_source_units_require_non_reused_host_content_pairs(self):
        target_ids = [
            self.add("target-q", "host-a.example", "Shared", "Same syndicated text."),
            self.add("target-q", "host-b.example", "Shared", "Same syndicated text."),
            self.add("target-q", "host-c.example", "Unique C1", "Unique content C1."),
            self.add("target-q", "host-c.example", "Unique C2", "Unique content C2."),
        ]
        assessment_id = self.assess(target_ids)
        report = audit_assessment_consensus(
            self.store, assessment_id, "target-q", min_target_sources=3,
        )
        self.assertEqual(report.target_support_hosts, 3)
        self.assertEqual(report.target_support_content_clusters, 3)
        self.assertEqual(report.target_support_units, 2)
        self.assertEqual(report.target_status, "insufficient")

    def test_donor_only_consensus_cannot_replace_missing_target_evidence(self):
        donor_ids = [
            self.add(f"donor-{i}", f"donor{i}.example", f"Independent {i}", f"Distinct report {i}.")
            for i in range(3)
        ]
        assessment_id = self.assess(donor_ids)
        report = audit_assessment_consensus(self.store, assessment_id, "target-q")
        self.assertEqual(report.target_status, "insufficient")
        self.assertEqual(report.donor_status, "supports")
        self.assertFalse(report.donor_corroboration_eligible)

    def test_consistent_donors_are_only_secondary_corroboration(self):
        target_ids = [
            self.add("target-q", "target-a.example", "Target A", "Target evidence A."),
            self.add("target-q", "target-b.example", "Target B", "Target evidence B."),
        ]
        donor_ids = [
            self.add(f"donor-{i}", f"donor{i}.example", f"Donor {i}", f"Donor evidence {i}.")
            for i in range(2)
        ]
        assessment_id = self.assess(target_ids + donor_ids)
        report = audit_assessment_consensus(self.store, assessment_id, "target-q")
        self.assertEqual(report.target_status, "supports")
        self.assertTrue(report.donor_corroboration_eligible)
        self.assertIn("target status remains unchanged", " ".join(report.reasons))

    def test_target_conflict_is_mixed_even_when_donors_agree(self):
        target_support = self.add("target-q", "target-a.example", "Support", "Support evidence.")
        target_contradict = self.add("target-q", "target-b.example", "Contradiction", "Contradicting evidence.")
        donor_ids = [
            self.add(f"donor-{i}", f"donor{i}.example", f"Donor {i}", f"Donor support {i}.")
            for i in range(3)
        ]
        assessment_id = self.assess([target_support] + donor_ids, [target_contradict])
        report = audit_assessment_consensus(
            self.store, assessment_id, "target-q", min_target_sources=1,
        )
        self.assertEqual(report.target_status, "mixed")
        self.assertFalse(report.donor_corroboration_eligible)

    def test_invalid_inputs_and_unknown_assessment_are_rejected(self):
        with self.assertRaises(ValueError):
            audit_assessment_consensus(self.store, "", "target-q")
        with self.assertRaises(KeyError):
            audit_assessment_consensus(self.store, "missing", "target-q")
        with self.assertRaises(ValueError):
            audit_assessment_consensus(self.store, "missing", "target-q", min_target_sources=0)


if __name__ == "__main__":
    unittest.main()
