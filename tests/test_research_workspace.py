import tempfile, unittest
from pathlib import Path
from novara_evidence import EvidenceRecord, SQLiteEvidenceStore
from novara_ingest import FixtureSearchProvider, SearchHit, SearchRequest, SearchResponse
from novara_research import EvidenceResearchWorkspace

class EvidenceWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store=SQLiteEvidenceStore(Path(self.tmp.name)/"workspace.sqlite3")
        response=SearchResponse("q1","fixture-v1","2026-12-20T10:00:00Z",(
            SearchHit("https://source-a.example/paper","Causal discovery result","Evidence supporting causal discovery."),
            SearchHit("https://source-b.example/report","Conflicting result","Evidence contradicting causal discovery."),
        ))
        self.workspace=EvidenceResearchWorkspace(FixtureSearchProvider("fixture-v1",[response]),self.store)
    def test_acquire_retrieve_and_manual_claim_review(self):
        ids=self.workspace.acquire(SearchRequest("q1","causal discovery",limit=2))
        self.assertEqual(len(ids),2); self.assertEqual(self.store.count(),2)
        self.assertTrue(self.workspace.search("causal discovery",query_id="q1"))
        rid=self.workspace.review_claim("Causal discovery claim",assessment_method="manual-review",status="contradicted",
            supporting_evidence_ids=(ids[0],),contradicting_evidence_ids=(ids[1],),claim_type="scientific")
        review=self.workspace.get_review(rid)
        self.assertEqual(review.status,"contradicted")
        self.assertEqual(review.supporting_evidence_ids,(ids[0],))
        self.assertEqual(review.contradicting_evidence_ids,(ids[1],))
        self.assertIsNone(review.confidence)
    def test_invalid_late_result_leaves_no_partial_evidence(self):
        response=SearchResponse("q1","fixture-v1","2026-12-20T10:00:00Z",(
            SearchHit("https://valid.example","Valid","valid"),SearchHit("file:///etc/passwd","Invalid","invalid")))
        workspace=EvidenceResearchWorkspace(FixtureSearchProvider("fixture-v1",[response]),self.store)
        with self.assertRaises(ValueError): workspace.acquire(SearchRequest("q1","query",limit=2))
        self.assertEqual(self.store.count(),0)
    def test_assessment_requires_existing_evidence(self):
        with self.assertRaises(KeyError):
            self.workspace.review_claim("Claim",assessment_method="manual",status="unverified",supporting_evidence_ids=("missing",))
    def test_refresh_observes_external_store_append(self):
        self.assertEqual(self.workspace.refresh(),0)
        self.store.add_record(EvidenceRecord(query_id="external",source_id="manual",source_type="note",
            source_uri="https://manual.example",retrieved_at="2026-12-20T10:00:00Z",title="Manual evidence",text="external evidence"))
        self.assertEqual(self.workspace.refresh(),1)
        self.assertTrue(self.workspace.search("external evidence"))
if __name__=="__main__": unittest.main()
