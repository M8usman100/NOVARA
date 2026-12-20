"""Evaluate NOVARA lexical retrieval on frozen TSV corpus/query/qrels files.

Input schemas:
  corpus.tsv: doc_id, title, text
  queries.tsv: query_id, query
  qrels.tsv: query_id, doc_id, relevance

Relevance judgments are integer graded labels; zero means non-relevant.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Mapping

from novara_search import Document, SearchIndex


def _read_tsv(path: str | Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames is None or any(name not in reader.fieldnames for name in required):
            raise ValueError(f"{path}: expected TSV columns {', '.join(required)}")
        return list(reader)


def load_corpus(path: str | Path) -> list[Document]:
    rows = _read_tsv(path, ("doc_id", "title", "text"))
    documents: list[Document] = []
    seen: set[str] = set()
    for row in rows:
        doc_id = row["doc_id"].strip()
        if not doc_id or doc_id in seen:
            raise ValueError(f"{path}: document IDs must be non-empty and unique: {doc_id!r}")
        seen.add(doc_id)
        documents.append(Document(doc_id, row["title"], row["text"]))
    return documents


def load_queries(path: str | Path) -> dict[str, str]:
    rows = _read_tsv(path, ("query_id", "query"))
    queries: dict[str, str] = {}
    for row in rows:
        query_id = row["query_id"].strip()
        if not query_id or query_id in queries:
            raise ValueError(f"{path}: query IDs must be non-empty and unique: {query_id!r}")
        queries[query_id] = row["query"]
    return queries


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    rows = _read_tsv(path, ("query_id", "doc_id", "relevance"))
    qrels: dict[str, dict[str, int]] = {}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        query_id, doc_id = row["query_id"].strip(), row["doc_id"].strip()
        if not query_id or not doc_id:
            raise ValueError(f"{path}: query_id and doc_id must be non-empty")
        try:
            relevance = int(row["relevance"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: relevance must be an integer") from exc
        if relevance < 0:
            raise ValueError(f"{path}: relevance cannot be negative")
        pair = (query_id, doc_id)
        if pair in seen:
            raise ValueError(f"{path}: duplicate qrel for {query_id!r}/{doc_id!r}")
        seen.add(pair)
        qrels.setdefault(query_id, {})[doc_id] = relevance
    return qrels


def evaluate(
    index: SearchIndex,
    queries: Mapping[str, str],
    qrels: Mapping[str, Mapping[str, int]],
    *,
    k: int = 10,
) -> dict:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    evaluated = []
    for query_id in sorted(queries):
        judgments = qrels.get(query_id, {})
        relevant = {doc_id for doc_id, grade in judgments.items() if grade > 0}
        if not relevant:
            continue
        ranked = [item.document.id for item in index.search(queries[query_id], limit=k)]
        hits = set(ranked) & relevant
        reciprocal_rank = next(
            (1.0 / rank for rank, doc_id in enumerate(ranked, 1)
             if judgments.get(doc_id, 0) > 0),
            0.0,
        )
        dcg = sum(
            (2 ** judgments.get(doc_id, 0) - 1) / __import__("math").log2(rank + 1)
            for rank, doc_id in enumerate(ranked, 1)
        )
        ideal = sorted(judgments.values(), reverse=True)[:k]
        idcg = sum(
            (2 ** grade - 1) / __import__("math").log2(rank + 1)
            for rank, grade in enumerate(ideal, 1)
        )
        evaluated.append({
            "query_id": query_id,
            "ndcg": dcg / idcg if idcg else 0.0,
            "mrr": reciprocal_rank,
            "recall": len(hits) / len(relevant),
            "relevant_count": len(relevant),
            "retrieved_ids": ranked,
        })
    if not evaluated:
        raise ValueError("no queries have at least one positive relevance judgment")
    count = len(evaluated)
    return {
        "query_count": count,
        "ndcg_at_k": sum(row["ndcg"] for row in evaluated) / count,
        "mrr_at_k": sum(row["mrr"] for row in evaluated) / count,
        "recall_at_k": sum(row["recall"] for row in evaluated) / count,
        "per_query": evaluated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="TSV: doc_id, title, text")
    parser.add_argument("--queries", required=True, help="TSV: query_id, query")
    parser.add_argument("--qrels", required=True, help="TSV: query_id, doc_id, relevance")
    parser.add_argument("--dataset", required=True, help="Dataset name, e.g. BEIR/scifact")
    parser.add_argument("--version", required=True, help="Pinned dataset version or commit")
    parser.add_argument("--split", required=True, help="Frozen split name")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    corpus = load_corpus(args.corpus)
    queries = load_queries(args.queries)
    qrels = load_qrels(args.qrels)
    index = SearchIndex()
    for document in corpus:
        index.add_document(document)
    metrics = evaluate(index, queries, qrels, k=args.k)
    print(json.dumps({
        "dataset": args.dataset,
        "dataset_version": args.version,
        "split": args.split,
        "retrieval": "novara_search.BM25",
        "k": args.k,
        "corpus_documents": len(corpus),
        "queries_loaded": len(queries),
        "qrels_loaded": sum(len(items) for items in qrels.values()),
        "metrics": {
            "nDCG@k": metrics["ndcg_at_k"],
            "MRR@k": metrics["mrr_at_k"],
            "Recall@k": metrics["recall_at_k"],
            "evaluated_queries": metrics["query_count"],
        },
        "per_query": metrics["per_query"],
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
