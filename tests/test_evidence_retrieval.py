import tempfile
import unittest
from pathlib import Path
from novara_evidence import EvidenceRecord, SQLiteEvidenceStore
from novara_research import EvidenceRetriever

class EvidenceRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store = SQLiteEvidenceStore(Path(self.tmp.name) / "evidence.sqlite3")
        self.a = self.store.add_record(EvidenceRecord(query_id="q-a", source_id="p-a", source_type="search", source_uri="https://a.example/1", retrieved_at="2026-12-20T10:00:00Z", title="Causal discovery methods", text="Constraint-based causal graph discovery."))
        self.b = self.store.add_record(EvidenceRecord(query_id="q-b", source_id="p-b", source_type="search", source_uri="https://b.example/2", retrieved_at="2026-12-20T11:00:00Z", title="Bayesian inference", text="Bayesian networks and probabilistic reasoning."))
    def test_ranked_retrieval_has_term_explanations(self):
        result = EvidenceRetriever(self.store).search("causal discovery")
        self.assertEqual(result[0].record.evidence_id, self.a)
        self.assertGreater(result[0].score, 0)
        self.assertIn("causal", [term for term, _ in result[0].term_scores])
    def test_query_and_source_filters(self):
        r = EvidenceRetriever(self.store)
        self.assertEqual([x.record.evidence_id for x in r.search("causal", query_id="q-a")], [self.a])
        self.assertEqual(r.search("causal", source_id="p-b"), [])
    def test_refresh_observes_new_records(self):
        r = EvidenceRetriever(self.store)
        self.store.add_record(EvidenceRecord(query_id="q-c", source_id="p-c", source_type="search", source_uri="https://c.example/3", retrieved_at="2026-12-20T12:00:00Z", title="Causal model", text="Causal inference structural models."))
        self.assertEqual(r.evidence_count, 2)
        self.assertEqual(r.refresh(), 3)
    def test_list_records_filter_and_pagination(self):
        self.assertEqual([x.evidence_id for x in self.store.list_records(query_id="q-a")], [self.a])
        self.assertEqual(self.store.list_records(source_id="p-b")[0].evidence_id, self.b)
        self.assertEqual([x.evidence_id for x in self.store.list_records(limit=1, offset=1)], [self.b])
    def test_invalid_pagination_and_search_args(self):
        r = EvidenceRetriever(self.store)
        for kw in ({"limit":0},{"limit":10001},{"offset":-1},{"limit":True}):
            with self.subTest(kw=kw), self.assertRaises((ValueError,TypeError)): self.store.list_records(**kw)
        for kw in ({"limit":0},{"query_id":" "},{"source_id":" "}):
            with self.subTest(kw=kw), self.assertRaises(ValueError): r.search("causal", **kw)

if __name__ == "__main__": unittest.main()
