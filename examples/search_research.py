"""Offline end-to-end example for search, evidence retrieval and claim review."""
from pathlib import Path
from tempfile import TemporaryDirectory
from novara_evidence import SQLiteEvidenceStore
from novara_ingest import FixtureSearchProvider, SearchHit, SearchRequest, SearchResponse
from novara_research import EvidenceResearchWorkspace

def main():
    response=SearchResponse("demo-query","fixture-v1","2026-12-20T10:00:00Z",(
        SearchHit("https://example.org/study-a","Study A","Results support the proposed causal relationship."),
        SearchHit("https://example.net/report-b","Report B","A separate analysis reports conflicting evidence."),
    ))
    provider=FixtureSearchProvider("fixture-v1",[response])
    with TemporaryDirectory() as directory:
        store=SQLiteEvidenceStore(Path(directory)/"evidence.sqlite3")
        workspace=EvidenceResearchWorkspace(provider,store)
        ids=workspace.acquire(SearchRequest("demo-query","causal relationship",limit=2))
        for result in workspace.search("causal relationship",query_id="demo-query"):
            print(f"{result.score:.4f} {result.record.source_uri}")
        review_id=workspace.review_claim("The proposed causal relationship is supported.",
            assessment_method="manual-review",status="contradicted",
            supporting_evidence_ids=(ids[0],),contradicting_evidence_ids=(ids[1],),
            claim_type="research-claim")
        print(workspace.get_review(review_id))
if __name__=="__main__": main()
