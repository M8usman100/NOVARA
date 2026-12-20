"""Synthetic benchmark for feedback-driven search-source selection.

This measures whether explicit binary relevance feedback lets NOVARA improve
on a deliberately misleading BM25 prior. It is not a real-web quality claim.
"""
from __future__ import annotations
import argparse
import json
import math
import random
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

from novara_evidence import EvidenceRecord
from novara_research import EvidenceSearchResult, SearchLearningAdapter
from novara_storage import SQLiteExperienceStore

_REWARD_PROBABILITIES = {
    "https://source-a.example/evidence": 0.20,
    "https://source-b.example/evidence": 0.85,
    "https://source-c.example/evidence": 0.60,
}
_BM25_SCORES = {
    "https://source-a.example/evidence": 0.90,
    "https://source-b.example/evidence": 0.60,
    "https://source-c.example/evidence": 0.30,
}


def _summary(values: list[float]) -> dict[str, float]:
    mean = statistics.fmean(values)
    radius = 1.96 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {"mean": mean, "ci95_lower": mean - radius, "ci95_upper": mean + radius}


def _fixture_results() -> list[EvidenceSearchResult]:
    titles = {
        "https://source-a.example/evidence": ("Top-ranked but weak", "BM25-high source"),
        "https://source-b.example/evidence": ("Relevant source", "Strong relevance source"),
        "https://source-c.example/evidence": ("Moderately relevant", "Medium relevance source"),
    }
    return [
        EvidenceSearchResult(
            record=EvidenceRecord(
                query_id="synthetic-query", source_id="synthetic-fixture",
                source_type="benchmark", source_uri=uri,
                retrieved_at="2026-12-20T00:00:00Z",
                title=titles[uri][0], text=titles[uri][1],
            ),
            score=_BM25_SCORES[uri], term_scores=(),
        )
        for uri in _BM25_SCORES
    ]


def run_benchmark(*, seeds: int = 20, horizon: int = 200) -> dict[str, object]:
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 2:
        raise ValueError("seeds must be an integer >= 2.")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 20:
        raise ValueError("horizon must be an integer >= 20.")

    results = _fixture_results()
    uris = list(_REWARD_PROBABILITIES)
    bm25_uri = max(_BM25_SCORES, key=_BM25_SCORES.get)
    per_seed: list[dict[str, float]] = []
    first_quarter_rewards: list[float] = []
    last_quarter_rewards: list[float] = []
    quarter = max(1, horizon // 4)

    for seed in range(seeds):
        feedback_rng = random.Random(seed * 3 + 17)
        selection_rng = random.Random(seed * 3 + 29)
        random_policy_rng = random.Random(seed * 3 + 41)
        uniforms = [feedback_rng.random() for _ in range(horizon)]
        bm25_total = sum(u < _REWARD_PROBABILITIES[bm25_uri] for u in uniforms)
        random_total = 0.0
        novara_total = 0.0
        novara_rewards: list[float] = []

        with TemporaryDirectory() as directory:
            store = SQLiteExperienceStore(Path(directory) / "learning.sqlite3")
            learner = SearchLearningAdapter(
                store, exploration_floor=0.15, temperature=0.2,
            )
            for u in uniforms:
                random_uri = random_policy_rng.choice(uris)
                random_total += float(u < _REWARD_PROBABILITIES[random_uri])
                selected = learner.choose_evidence(
                    "synthetic causal discovery query", results, rng=selection_rng,
                )
                reward = float(u < _REWARD_PROBABILITIES[selected.result.record.source_uri])
                novara_rewards.append(reward)
                novara_total += reward
                learner.record_feedback(selected.decision_id, reward)

        per_seed.append({
            "bm25_top": bm25_total / horizon,
            "random": random_total / horizon,
            "novara": novara_total / horizon,
        })
        first_quarter_rewards.append(statistics.fmean(novara_rewards[:quarter]))
        last_quarter_rewards.append(statistics.fmean(novara_rewards[-quarter:]))

    bm25 = [row["bm25_top"] for row in per_seed]
    random_baseline = [row["random"] for row in per_seed]
    novara = [row["novara"] for row in per_seed]
    vs_bm25 = _summary([n - b for n, b in zip(novara, bm25)])
    vs_random = _summary([n - r for n, r in zip(novara, random_baseline)])
    novara_summary = _summary(novara)
    random_summary = _summary(random_baseline)
    bm25_summary = _summary(bm25)
    return {
        "benchmark": "novara-search-feedback-synthetic-v1",
        "seeds": seeds,
        "horizon": horizon,
        "reward_probabilities": dict(_REWARD_PROBABILITIES),
        "bm25_scores": dict(_BM25_SCORES),
        "summary": {
            "bm25_top": bm25_summary,
            "random": random_summary,
            "novara": novara_summary,
            "novara_minus_bm25": vs_bm25,
            "novara_minus_random": vs_random,
            "novara_first_quarter_mean": statistics.fmean(first_quarter_rewards),
            "novara_last_quarter_mean": statistics.fmean(last_quarter_rewards),
        },
        "promotion_eligible": (
            vs_bm25["ci95_lower"] > 0.0 and vs_random["ci95_lower"] > 0.0
        ),
        "automatic_adoption": False,
        "per_seed": per_seed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = run_benchmark(seeds=args.seeds, horizon=args.horizon)
    except ValueError as exc:
        parser.error(str(exc))
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
