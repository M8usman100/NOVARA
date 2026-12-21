"""Reliability diagnostics for query-normalized BM25 scores against explicit feedback."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Iterable, Mapping


def evaluate_relevance_calibration(
    history: Iterable[Mapping[str, Any]],
    *,
    bins: int = 10,
    bootstrap_samples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Audit stored normalized BM25 scores against observed 0-1 feedback.

    The stored score is normalized against the maximum score in each query;
    it is not a calibrated probability. This is descriptive score/reward
    reliability analysis, not a causal policy evaluation. Bootstrap resampling
    is clustered by query context.
    """
    if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= 100:
        raise ValueError("bins must be an integer between 2 and 100.")
    if (isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int)
            or bootstrap_samples < 100):
        raise ValueError("bootstrap_samples must be an integer >= 100.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    rows = list(history)
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    skipped_pending = 0
    skipped_incomplete = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("history rows must be mappings.")
        if row.get("status") != "observed":
            skipped_pending += 1
            continue
        prediction = row.get("predicted_reward")
        reward = row.get("reward")
        context = row.get("context")
        if prediction is None or reward is None or not isinstance(context, str) or not context:
            skipped_incomplete += 1
            continue
        if (isinstance(prediction, bool) or not isinstance(prediction, (int, float))
                or not math.isfinite(prediction) or not 0.0 <= prediction <= 1.0):
            raise ValueError("predicted_reward must be finite and between 0 and 1.")
        if (isinstance(reward, bool) or not isinstance(reward, (int, float))
                or not math.isfinite(reward) or not 0.0 <= reward <= 1.0):
            raise ValueError("reward must be finite and between 0 and 1.")
        grouped[context].append((float(prediction), float(reward)))

    valid_rows = [item for group in grouped.values() for item in group]
    if not valid_rows:
        raise ValueError("no completed decisions with valid predictions and feedback.")

    def brier(items: list[tuple[float, float]]) -> float:
        return math.fsum((prediction - reward) ** 2 for prediction, reward in items) / len(items)

    def mae(items: list[tuple[float, float]]) -> float:
        return math.fsum(abs(prediction - reward) for prediction, reward in items) / len(items)

    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for prediction, reward in valid_rows:
        index = min(int(prediction * bins), bins - 1)
        buckets[index].append((prediction, reward))

    reliability = []
    ece_sum = 0.0
    mce = 0.0
    for index, bucket in enumerate(buckets):
        if not bucket:
            continue
        mean_prediction = math.fsum(p for p, _ in bucket) / len(bucket)
        observed_rate = math.fsum(r for _, r in bucket) / len(bucket)
        gap = abs(mean_prediction - observed_rate)
        ece_sum += len(bucket) / len(valid_rows) * gap
        mce = max(mce, gap)
        reliability.append({
            "bin": index,
            "lower_bound": index / bins,
            "upper_bound": (index + 1) / bins,
            "count": len(bucket),
            "mean_prediction": mean_prediction,
            "observed_relevance": observed_rate,
            "absolute_calibration_gap": gap,
        })

    contexts = list(grouped)
    interval = None
    valid_replicates = 0
    if len(contexts) >= 2:
        rng = random.Random(seed)
        estimates = []
        for _ in range(bootstrap_samples):
            sample = []
            for _ in contexts:
                sample.extend(grouped[rng.choice(contexts)])
            estimates.append(brier(sample))
        estimates.sort()
        low_index = max(0, min(len(estimates) - 1, int(0.025 * (len(estimates) - 1))))
        high_index = max(0, min(len(estimates) - 1, int(0.975 * (len(estimates) - 1))))
        interval = (estimates[low_index], estimates[high_index])
        valid_replicates = len(estimates)

    return {
        "experiment": "novara-relevance-calibration-v1",
        "total_decisions": len(rows),
        "valid_decisions": len(valid_rows),
        "unique_contexts": len(contexts),
        "skipped_pending": skipped_pending,
        "skipped_incomplete": skipped_incomplete,
        "mean_normalized_score": math.fsum(p for p, _ in valid_rows) / len(valid_rows),
        "observed_relevance_rate": math.fsum(r for _, r in valid_rows) / len(valid_rows),
        "brier_score": brier(valid_rows),
        "brier_score_context_bootstrap_95ci": interval,
        "bootstrap_valid_replicates": valid_replicates,
        "mean_absolute_error": mae(valid_rows),
        "expected_calibration_error": ece_sum,
        "maximum_calibration_error": mce,
        "reliability_bins": reliability,
        "score_semantics": "query-normalized BM25 score; not a calibrated probability",
        "interpretation": (
            "Descriptive score/reward reliability against explicit feedback only; "
            "not a causal estimate, calibrated probability, or proof that labels are ground truth."
        ),
    }
