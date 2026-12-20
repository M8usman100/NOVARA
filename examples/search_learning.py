"""Interactive fixture example for feedback-driven evidence selection."""
from pathlib import Path
from novara_evidence import SQLiteEvidenceStore
from novara_ingest import FixtureSearchProvider, SearchHit, SearchRequest, SearchResponse
from novara_research import EvidenceResearchWorkspace, SearchLearningAdapter
from novara_storage import SQLiteExperienceStore

def main():
    query = "causal discovery"
    response = SearchResponse("demo-query", "fixture-v1", "2026-12-20T10:00:00Z", (
        SearchHit("https://example.org/study-a", "Study A", "Results support the proposed causal relationship."),
        SearchHit("https://example.net/report-b", "Report B", "A separate analysis reports conflicting evidence."),
    ))
    evidence_store = SQLiteEvidenceStore(Path("novara_evidence.sqlite3"))
    workspace = EvidenceResearchWorkspace(FixtureSearchProvider("fixture-v1", [response]), evidence_store)
    workspace.acquire(SearchRequest("demo-query", query, limit=2))
    results = workspace.search(query, query_id="demo-query")
    learner = SearchLearningAdapter(SQLiteExperienceStore(Path("novara_search_feedback.sqlite3")))
    decision = learner.choose_evidence(query, results)
    print(f"Selected: {decision.result.record.title}")
    print(f"Source: {decision.result.record.source_uri}")
    print(f"Selection propensity: {decision.selection_probability:.4f}")
    reward = float(input("Relevance feedback (0 = irrelevant, 1 = relevant): "))
    observation_id = learner.record_feedback(decision.decision_id, reward)
    print(f"Stored feedback observation: {observation_id}")
    print(learner.report(query, decision.result.record.source_uri))

if __name__ == "__main__":
    main()
