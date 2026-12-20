import tempfile
import unittest
from pathlib import Path
from novara_evidence import SQLiteEvidenceStore
from novara_ingest import EvidenceIngestor, FixtureSearchProvider, SearchHit, SearchRequest, SearchResponse

class SearchIngestionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store = SQLiteEvidenceStore(Path(self.tmp.name) / "evidence.sqlite3")
        self.request = SearchRequest("q1", "causal discovery", 2)
        self.response = SearchResponse("q1", "fixture-v1", "2026-12-20T10:00:00+05:00", (SearchHit("https://example.org/paper#abstract", "Paper", "Untrusted abstract.", "2026-12-19T00:00:00Z", license="CC-BY-4.0", usage_policy="metadata-and-snippet"),))
        self.provider = FixtureSearchProvider("fixture-v1", [self.response])
    def test_replay_persists_provenance_and_normalized_uri(self):
        ids = EvidenceIngestor(self.provider, self.store).ingest(self.request)
        item = self.store.get_record(ids[0])
        self.assertEqual(item.query_id, "q1"); self.assertEqual(item.source_id, "fixture-v1")
        self.assertEqual(item.source_uri, "https://example.org/paper"); self.assertEqual(item.license, "CC-BY-4.0")
    def test_missing_fixture(self):
        with self.assertRaises(KeyError): self.provider.search(SearchRequest("missing", "x"))
    def test_provider_identity_mismatch(self):
        p = FixtureSearchProvider("fixture-v1", [SearchResponse("q1", "spoof", self.response.retrieved_at, ())])
        with self.assertRaises(ValueError): EvidenceIngestor(p, self.store).ingest(self.request)
    def test_result_limit(self):
        hits = (self.response.hits[0],) * 3
        p = FixtureSearchProvider("fixture-v1", [SearchResponse("q1", "fixture-v1", self.response.retrieved_at, hits)])
        with self.assertRaises(ValueError): EvidenceIngestor(p, self.store).ingest(self.request)
    def test_query_lineage_mismatch(self):
        class MismatchedProvider:
            provider_id = "fixture-v1"
            def search(inner, request):
                return SearchResponse("wrong-query", "fixture-v1", self.response.retrieved_at, ())
        with self.assertRaises(ValueError): EvidenceIngestor(MismatchedProvider(), self.store).ingest(self.request)
    def test_unsafe_uri(self):
        hit = SearchHit("file:///etc/passwd", "title", "text")
        p = FixtureSearchProvider("fixture-v1", [SearchResponse("q1", "fixture-v1", self.response.retrieved_at, (hit,))])
        with self.assertRaises(ValueError): EvidenceIngestor(p, self.store).ingest(self.request)
    def test_content_limit(self):
        hit = SearchHit("https://example.org", "title", "12345")
        p = FixtureSearchProvider("fixture-v1", [SearchResponse("q1", "fixture-v1", self.response.retrieved_at, (hit,))])
        with self.assertRaises(ValueError): EvidenceIngestor(p, self.store, max_text_chars=4).ingest(self.request)
    def test_timezone_required(self):
        p = FixtureSearchProvider("fixture-v1", [SearchResponse("q1", "fixture-v1", "2026-12-20T10:00:00", ())])
        with self.assertRaises(ValueError): EvidenceIngestor(p, self.store).ingest(self.request)
    def test_duplicates_from_distinct_urls_are_retained(self):
        hits = (SearchHit("https://a.example/x", "Same", "Body"), SearchHit("https://b.example/x", "Same", "Body"))
        p = FixtureSearchProvider("fixture-v1", [SearchResponse("q1", "fixture-v1", self.response.retrieved_at, hits)])
        ids = EvidenceIngestor(p, self.store).ingest(self.request)
        self.assertEqual(self.store.count(), 2); self.assertEqual(self.store.find_duplicates(ids[0]), [ids[1]])
    def test_invalid_limits(self):
        for value in (0, 101, True, 1.5):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)): SearchRequest("id", "q", value)

if __name__ == "__main__": unittest.main()
