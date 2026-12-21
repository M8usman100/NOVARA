"""Command-line interface for persistent NOVARA search, learning and evidence review."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import sqlite3
import sys
import uuid
from novara_evidence import EvidenceAssessment, SQLiteEvidenceStore, audit_assessment_consensus
from novara_ingest import BraveLLMContextProvider, BraveSearchProvider, SearchRequest
from novara_storage import SQLiteExperienceStore
from .evolution import run_search_policy_evolution
from .learning import SearchLearningAdapter
from .off_policy import evaluate_logged_policy
from .retrieval import EvidenceRetriever
from .workspace import EvidenceResearchWorkspace


def _emit(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def _ids(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    result = tuple(part.strip() for part in value.split(",") if part.strip())
    if len(set(result)) != len(result):
        raise ValueError("Evidence IDs must not contain duplicates.")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="novara", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    search = commands.add_parser("search", help="Search the web and persist provenance-aware evidence.")
    search.add_argument("query")
    search.add_argument("--db", default="novara-evidence.sqlite3")
    search.add_argument("--limit", type=int, default=10, choices=range(1, 21))
    search.add_argument("--country", default="PK")
    search.add_argument("--language", default="en")
    search.add_argument("--query-id")

    context_search = commands.add_parser("search-context", help="Search with Brave LLM Context and persist extracted evidence.")
    context_search.add_argument("query")
    context_search.add_argument("--db", default="novara-evidence.sqlite3")
    context_search.add_argument("--limit", type=int, default=10, choices=range(1, 51))
    context_search.add_argument("--country", default="ALL")
    context_search.add_argument("--language", default="en")
    context_search.add_argument("--safesearch", choices=("off", "moderate", "strict"), default="moderate")
    context_search.add_argument("--context-threshold", choices=("disabled", "strict", "balanced", "lenient"), default="balanced")
    context_search.add_argument("--max-tokens", type=int, default=8192)
    context_search.add_argument("--timeout", type=float, default=15.0)
    context_search.add_argument("--query-id")

    retrieve = commands.add_parser("retrieve", help="Rank previously stored evidence with BM25.")
    retrieve.add_argument("query")
    retrieve.add_argument("--db", default="novara-evidence.sqlite3")
    retrieve.add_argument("--limit", type=int, default=10)
    retrieve.add_argument("--query-id")
    retrieve.add_argument("--source-id")

    select = commands.add_parser("select", help="Select one retrieved source using persistent relevance feedback.")
    select.add_argument("query")
    select.add_argument("--db", default="novara-evidence.sqlite3")
    select.add_argument("--learning-db", default="novara-learning.sqlite3")
    select.add_argument("--limit", type=int, default=10)
    select.add_argument("--query-id")
    select.add_argument("--source-id")

    pending = commands.add_parser("pending", help="List selections awaiting relevance feedback.")
    pending.add_argument("--learning-db", default="novara-learning.sqlite3")
    pending.add_argument("--limit", type=int, default=50)

    feedback = commands.add_parser("feedback", help="Record a 0–1 relevance reward for a previous selection.")
    feedback.add_argument("decision_id")
    feedback.add_argument("reward", type=float)
    feedback.add_argument("--learning-db", default="novara-learning.sqlite3")

    off_policy = commands.add_parser("off-policy", help="Compare baseline or configured NOVARA policies using logged propensities.")
    off_policy.add_argument("--learning-db", default="novara-learning.sqlite3")
    off_policy.add_argument("--limit", type=int, default=10000)
    off_policy.add_argument("--max-weight", type=float)
    off_policy.add_argument("--bootstrap-samples", type=int, default=1000)
    off_policy.add_argument("--seed", type=int, default=0)
    off_policy.add_argument("--min-contexts", type=int, default=10)
    off_policy.add_argument("--min-ess", type=float, default=20.0)
    off_policy.add_argument(
        "--configuration-json",
        help="Optional JSON object with exploration, peer_weight, novelty_weight, "
             "cost_weight, temperature and exploration_floor.",
    )

    evolve_search = commands.add_parser(
        "evolve-search",
        help="Select a search policy on development feedback and test once on a chronological holdout.",
    )
    evolve_search.add_argument("--learning-db", default="novara-learning.sqlite3")
    evolve_search.add_argument("--limit", type=int, default=100000)
    evolve_search.add_argument("--development-fraction", type=float, default=0.7)
    evolve_search.add_argument("--min-contexts", type=int, default=10)
    evolve_search.add_argument("--min-ess", type=float, default=20.0)
    evolve_search.add_argument("--bootstrap-samples", type=int, default=1000)
    evolve_search.add_argument("--seed", type=int, default=0)

    calibration = commands.add_parser(
        "calibration-report",
        help="Audit predicted relevance against observed feedback with query-clustered uncertainty.",
    )
    calibration.add_argument("--learning-db", default="novara-learning.sqlite3")
    calibration.add_argument("--limit", type=int, default=100000)
    calibration.add_argument("--bins", type=int, default=10)
    calibration.add_argument("--bootstrap-samples", type=int, default=1000)
    calibration.add_argument("--seed", type=int, default=0)

    learning_report = commands.add_parser("learning-report", help="Report learned outcomes for a query/source pair.")
    learning_report.add_argument("query")
    learning_report.add_argument("source_uri")
    learning_report.add_argument("--learning-db", default="novara-learning.sqlite3")

    listing = commands.add_parser("list", help="List stored evidence records.")
    listing.add_argument("--db", default="novara-evidence.sqlite3")
    listing.add_argument("--limit", type=int, default=50)
    listing.add_argument("--query-id")
    listing.add_argument("--source-id")

    review = commands.add_parser("review", help="Record an explicit evidence-backed claim assessment.")
    review.add_argument("claim")
    review.add_argument("--db", default="novara-evidence.sqlite3")
    review.add_argument("--method", required=True)
    review.add_argument("--status", required=True, choices=("unverified", "corroborated", "contradicted", "stale", "rejected"))
    review.add_argument("--supports", help="Comma-separated evidence IDs.")
    review.add_argument("--contradicts", help="Comma-separated evidence IDs.")
    review.add_argument("--claim-type", default="unspecified")
    review.add_argument("--version", default="1")
    review.add_argument("--confidence", type=float)

    show = commands.add_parser("show-review", help="Read a saved claim assessment.")
    show.add_argument("assessment_id")
    show.add_argument("--db", default="novara-evidence.sqlite3")

    consensus = commands.add_parser(
        "consensus", help="Audit target-local evidence and detect concentrated donor consensus."
    )
    consensus.add_argument("assessment_id")
    consensus.add_argument("--target-query-id", required=True)
    consensus.add_argument("--db", default="novara-evidence.sqlite3")
    consensus.add_argument("--min-target-sources", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "search":
            store = SQLiteEvidenceStore(args.db)
            query_id = args.query_id or str(uuid.uuid4())
            provider = BraveSearchProvider(country=args.country, search_lang=args.language)
            workspace = EvidenceResearchWorkspace(provider, store)
            evidence_ids = workspace.acquire(SearchRequest(query_id, args.query, args.limit))
            results = workspace.search(args.query, limit=args.limit, query_id=query_id)
            _emit({
                "query_id": query_id, "provider_id": provider.provider_id,
                "stored_count": len(evidence_ids),
                "results": [{
                    "evidence_id": item.record.evidence_id, "title": item.record.title,
                    "source_uri": item.record.source_uri, "score": item.score,
                } for item in results],
            })
            return 0

        if args.command == "search-context":
            store = SQLiteEvidenceStore(args.db)
            query_id = args.query_id or str(uuid.uuid4())
            provider = BraveLLMContextProvider(
                country=args.country, search_lang=args.language,
                safesearch=args.safesearch,
                context_threshold_mode=args.context_threshold,
                max_tokens=args.max_tokens, timeout=args.timeout,
            )
            workspace = EvidenceResearchWorkspace(provider, store)
            evidence_ids = workspace.acquire(SearchRequest(query_id, args.query, args.limit))
            results = workspace.search(args.query, limit=args.limit, query_id=query_id)
            _emit({
                "query_id": query_id, "provider_id": provider.provider_id,
                "search_mode": "llm-context", "stored_count": len(evidence_ids),
                "results": [{
                    "evidence_id": item.record.evidence_id, "title": item.record.title,
                    "source_uri": item.record.source_uri, "score": item.score,
                } for item in results],
            })
            return 0

        if args.command == "retrieve":
            if not 1 <= args.limit <= 10000:
                raise ValueError("limit must be between 1 and 10000.")
            results = EvidenceRetriever(SQLiteEvidenceStore(args.db)).search(
                args.query, limit=args.limit, query_id=args.query_id, source_id=args.source_id,
            )
            _emit({"count": len(results), "results": [{
                "evidence_id": item.record.evidence_id, "query_id": item.record.query_id,
                "source_id": item.record.source_id, "title": item.record.title,
                "source_uri": item.record.source_uri, "score": item.score,
                "term_scores": dict(item.term_scores),
            } for item in results]})
            return 0

        if args.command == "select":
            if not 1 <= args.limit <= 1000:
                raise ValueError("select limit must be between 1 and 1000.")
            results = EvidenceRetriever(SQLiteEvidenceStore(args.db)).search(
                args.query, limit=args.limit, query_id=args.query_id, source_id=args.source_id,
            )
            learner = SearchLearningAdapter(SQLiteExperienceStore(args.learning_db))
            chosen = learner.choose_evidence(args.query, results)
            _emit({
                "decision_id": chosen.decision_id,
                "evidence_id": chosen.result.record.evidence_id,
                "query_id": chosen.result.record.query_id,
                "source_uri": chosen.result.record.source_uri,
                "title": chosen.result.record.title,
                "predicted_relevance": chosen.predicted_relevance,
                "selection_probability": chosen.selection_probability,
                "decision_score": chosen.decision.score,
            })
            return 0

        if args.command == "pending":
            if not 1 <= args.limit <= 10000:
                raise ValueError("limit must be between 1 and 10000.")
            decisions = SQLiteExperienceStore(args.learning_db).pending_decisions(limit=args.limit)
            _emit({"count": len(decisions), "decisions": decisions})
            return 0

        if args.command == "feedback":
            learner = SearchLearningAdapter(SQLiteExperienceStore(args.learning_db))
            observation_id = learner.record_feedback(args.decision_id, args.reward)
            _emit({"observation_id": observation_id, "decision_id": args.decision_id, "reward": args.reward})
            return 0

        if args.command == "off-policy":
            if not 1 <= args.limit <= 100000:
                raise ValueError("off-policy limit must be between 1 and 100000.")
            history = SQLiteExperienceStore(args.learning_db).decision_history(limit=args.limit)
            policies = ["bm25_top", "uniform"]
            if args.configuration_json:
                configuration = json.loads(args.configuration_json)
                if not isinstance(configuration, dict):
                    raise ValueError("--configuration-json must decode to a JSON object.")
                policies.append(configuration)
            reports = {}
            for policy in policies:
                estimate = evaluate_logged_policy(
                    history, policy, max_weight=args.max_weight,
                    bootstrap_samples=args.bootstrap_samples, seed=args.seed,
                    min_contexts=args.min_contexts,
                    min_effective_sample_size=args.min_ess,
                )
                label = "configuration" if isinstance(policy, dict) else policy
                reports[label] = asdict(estimate)
            _emit({"decision_count": len(history), "estimates": reports})
            return 0

        if args.command == "evolve-search":
            if not 1 <= args.limit <= 100000:
                raise ValueError("evolve-search limit must be between 1 and 100000.")
            history = SQLiteExperienceStore(args.learning_db).decision_history(
                limit=args.limit, newest_first=True,
            )
            report = run_search_policy_evolution(
                history,
                development_fraction=args.development_fraction,
                min_contexts_per_split=args.min_contexts,
                min_effective_sample_size=args.min_ess,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed,
            )
            _emit(report)
            return 0

        if args.command == "calibration-report":
            if not 1 <= args.limit <= 100000:
                raise ValueError("calibration-report limit must be between 1 and 100000.")
            history = SQLiteExperienceStore(args.learning_db).decision_history(
                limit=args.limit, newest_first=True,
            )
            from .calibration import evaluate_relevance_calibration
            _emit(evaluate_relevance_calibration(
                history, bins=args.bins,
                bootstrap_samples=args.bootstrap_samples, seed=args.seed,
            ))
            return 0

        if args.command == "learning-report":
            report = SearchLearningAdapter(SQLiteExperienceStore(args.learning_db)).report(
                args.query, args.source_uri,
            )
            _emit(report)
            return 0

        if args.command == "list":
            if not 1 <= args.limit <= 10000:
                raise ValueError("limit must be between 1 and 10000.")
            records = SQLiteEvidenceStore(args.db).list_records(
                query_id=args.query_id, source_id=args.source_id, limit=args.limit,
            )
            _emit({"count": len(records), "records": [{
                "evidence_id": r.evidence_id, "query_id": r.query_id,
                "source_id": r.source_id, "source_type": r.source_type,
                "title": r.title, "source_uri": r.source_uri,
                "retrieved_at": r.retrieved_at, "published_at": r.published_at,
                "license": r.license, "usage_policy": r.usage_policy,
            } for r in records]})
            return 0

        if args.command == "review":
            assessment = EvidenceAssessment(
                claim=args.claim, assessment_method=args.method, status=args.status,
                supporting_evidence_ids=_ids(args.supports),
                contradicting_evidence_ids=_ids(args.contradicts),
                confidence=args.confidence, claim_type=args.claim_type,
                model_or_rule_version=args.version,
            )
            assessment_id = SQLiteEvidenceStore(args.db).add_assessment(assessment)
            _emit({"assessment_id": assessment_id, "status": args.status})
            return 0

        if args.command == "show-review":
            assessment = SQLiteEvidenceStore(args.db).get_assessment(args.assessment_id)
            if assessment is None:
                raise KeyError(f"Unknown assessment_id: {args.assessment_id}")
            _emit(asdict(assessment))
            return 0

        if args.command == "consensus":
            report = audit_assessment_consensus(
                SQLiteEvidenceStore(args.db),
                args.assessment_id,
                args.target_query_id,
                min_target_sources=args.min_target_sources,
            )
            _emit(asdict(report))
            return 0

    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RuntimeError, ConnectionError, PermissionError) as exc:
        print(f"novara: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
