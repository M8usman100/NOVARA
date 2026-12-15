"""Contextual NOVARA evaluation on the full Open Bandit Dataset.

Trains on the random-logging campaign, then evaluates on a chronological
random holdout and the separate BTS logging campaign using IPS, SNIPS, and
doubly robust estimates. Dataset rows are streamed from the official ZIP.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import statistics
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TextIO

from novara import AdaptiveDecisionEngine, AdaptivePolicy, Candidate

USER_FIELDS = tuple(f"user_feature_{i}" for i in range(4))
AFFINITY_PREFIX = "user-item_affinity_"
ITEM_NUMERIC = "item_feature_0"
ITEM_CATEGORICAL = tuple(f"item_feature_{i}" for i in range(1, 4))


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


class ContextualRewardModel:
    """Online logistic reward model with shared user/item feature weights."""

    def __init__(self, *, learning_rate: float = 0.04, l2: float = 1e-5) -> None:
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not math.isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and non-negative.")
        self.learning_rate = learning_rate
        self.l2 = l2
        self.weights: dict[tuple[str, ...], float] = {}

    @staticmethod
    def _features(
        row: dict[str, str],
        action: int,
        position: int,
        item: dict[str, str],
    ) -> list[tuple[tuple[str, ...], float]]:
        user = [row[field] for field in USER_FIELDS]
        features: list[tuple[tuple[str, ...], float]] = [
            (("bias",), 1.0),
            (("position", str(position)), 1.0),
            (("item", str(action)), 1.0),
        ]
        for index, value in enumerate(user):
            features.append((("user", str(index), value), 1.0))
        numeric = float(item[ITEM_NUMERIC])
        if not math.isfinite(numeric):
            raise ValueError("Non-finite item numeric feature.")
        features.append((("item_numeric",), numeric))
        categories = [item[field] for field in ITEM_CATEGORICAL]
        for index, value in enumerate(categories, start=1):
            features.append((("item_category", str(index), value), 1.0))
        affinity = float(row[f"{AFFINITY_PREFIX}{action}"])
        if not math.isfinite(affinity) or affinity < 0:
            raise ValueError("Affinity features must be finite and non-negative.")
        features.append((("affinity",), math.log1p(affinity)))
        features.append((("user_item_cross", user[0], categories[0]), 1.0))
        features.append((("user_item_cross", user[1], categories[1]), 1.0))
        return features

    def predict(
        self,
        row: dict[str, str],
        action: int,
        position: int,
        item: dict[str, str],
    ) -> float:
        score = sum(
            self.weights.get(key, 0.0) * value
            for key, value in self._features(row, action, position, item)
        )
        return sigmoid(score)

    def update(
        self,
        row: dict[str, str],
        action: int,
        position: int,
        item: dict[str, str],
        reward: int,
    ) -> float:
        features = self._features(row, action, position, item)
        prediction = sigmoid(sum(
            self.weights.get(key, 0.0) * value for key, value in features
        ))
        error = reward - prediction
        updates = {
            key: self.weights.get(key, 0.0)
            + self.learning_rate * (
                error * value - self.l2 * self.weights.get(key, 0.0)
            )
            for key, value in features
        }
        if not all(math.isfinite(value) for value in updates.values()):
            raise ValueError("Model update produced non-finite weights.")
        self.weights.update(updates)
        return prediction

    def prepare_items(
        self,
        item_context: list[dict[str, str]],
    ) -> list[tuple[float, str, str]]:
        """Precompute item-only terms once after model training."""
        prepared = []
        for action, item in enumerate(item_context):
            score = self.weights.get(("item", str(action)), 0.0)
            numeric = float(item[ITEM_NUMERIC])
            score += self.weights.get(("item_numeric",), 0.0) * numeric
            categories = [item[field] for field in ITEM_CATEGORICAL]
            for index, value in enumerate(categories, start=1):
                score += self.weights.get(
                    ("item_category", str(index), value), 0.0
                )
            prepared.append((score, categories[0], categories[1]))
        return prepared

    def score_all(
        self,
        row: dict[str, str],
        position: int,
        item_context: list[dict[str, str]],
        prepared_items: list[tuple[float, str, str]] | None = None,
    ) -> list[float]:
        if prepared_items is None:
            prepared_items = self.prepare_items(item_context)
        user = [row[field] for field in USER_FIELDS]
        weights = self.weights
        base = weights.get(("bias",), 0.0)
        base += weights.get(("position", str(position)), 0.0)
        for index, value in enumerate(user):
            base += weights.get(("user", str(index), value), 0.0)
        affinity_weight = weights.get(("affinity",), 0.0)
        results = []
        for action, (item_score, category_1, category_2) in enumerate(prepared_items):
            affinity = float(row[f"{AFFINITY_PREFIX}{action}"])
            if not math.isfinite(affinity) or affinity < 0:
                raise ValueError("Affinity features must be finite and non-negative.")
            score = base + item_score
            score += weights.get(
                ("user_item_cross", user[0], category_1), 0.0
            )
            score += weights.get(
                ("user_item_cross", user[1], category_2), 0.0
            )
            score += affinity_weight * math.log1p(affinity)
            results.append(sigmoid(score))
        return results


@dataclass
class OnlineMoments:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def ci95(self) -> tuple[float, float]:
        if self.count < 2:
            return (self.mean, self.mean)
        se = math.sqrt((self.m2 / (self.count - 1)) / self.count)
        return (self.mean - 1.96 * se, self.mean + 1.96 * se)


class OPEAccumulator:
    def __init__(
        self,
        name: str,
        *,
        block_size: int = 1_000,
        bootstrap_replicates: int = 2_000,
    ) -> None:
        if block_size < 2:
            raise ValueError("block_size must be at least 2.")
        if bootstrap_replicates < 100:
            raise ValueError("bootstrap_replicates must be at least 100.")
        self.name = name
        self.block_size = block_size
        self.bootstrap_replicates = bootstrap_replicates
        self.blocks: list[tuple[int, float, float, float, float]] = []
        self._block_count = 0
        self._block_dr = 0.0
        self._block_ips = 0.0
        self._block_reward_weighted = 0.0
        self._block_weight = 0.0
        self.ips = OnlineMoments()
        self.dr = OnlineMoments()
        self.direct = OnlineMoments()
        self.weight_sum = 0.0
        self.weight_sq_sum = 0.0
        self.snips_reward_sum = 0.0
        self.clipped_weight_sum = 0.0
        self.clipped_reward_sum = 0.0
        self.max_weight = 0.0
        self.support = 0
        self.supported_clicks = 0

    def add(
        self,
        *,
        probability: float,
        logging_probability: float,
        reward: int,
        q_logged: float,
        q_policy: float,
    ) -> None:
        weight = probability / logging_probability
        ips_value = weight * reward
        dr_value = q_policy + weight * (reward - q_logged)
        self.ips.add(ips_value)
        self.dr.add(dr_value)
        self.direct.add(q_policy)
        self.weight_sum += weight
        self.weight_sq_sum += weight * weight
        self.snips_reward_sum += ips_value
        clipped = min(weight, 20.0)
        self.clipped_weight_sum += clipped
        self.clipped_reward_sum += clipped * reward
        self.max_weight = max(self.max_weight, weight)
        if probability > 0:
            self.support += 1
            if reward:
                self.supported_clicks += 1
        self._block_count += 1
        self._block_dr += dr_value
        self._block_ips += ips_value
        self._block_reward_weighted += ips_value
        self._block_weight += weight
        if self._block_count == self.block_size:
            self._flush_block()

    def _flush_block(self) -> None:
        if self._block_count:
            self.blocks.append((
                self._block_count,
                self._block_dr,
                self._block_ips,
                self._block_reward_weighted,
                self._block_weight,
            ))
            self._block_count = 0
            self._block_dr = 0.0
            self._block_ips = 0.0
            self._block_reward_weighted = 0.0
            self._block_weight = 0.0

    @staticmethod
    def _percentile(values: list[float], probability: float) -> float:
        ordered = sorted(values)
        position = (len(ordered) - 1) * probability
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        fraction = position - lower
        return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction

    def _block_bootstrap(self, dataset: str) -> dict[str, float | None]:
        self._flush_block()
        if len(self.blocks) < 2:
            return {
                "dr_block_ci95_low": None,
                "dr_block_ci95_high": None,
                "ips_block_ci95_low": None,
                "ips_block_ci95_high": None,
                "snips_block_ci95_low": None,
                "snips_block_ci95_high": None,
            }
        seed = 20261215 + sum(
            (index + 1) * ord(char)
            for index, char in enumerate(f"{dataset}|{self.name}")
        )
        rng = random.Random(seed)
        dr_samples: list[float] = []
        ips_samples: list[float] = []
        snips_samples: list[float] = []
        undefined_snips_replicate = False
        block_count = len(self.blocks)
        for _ in range(self.bootstrap_replicates):
            count = 0
            dr_sum = ips_sum = reward_sum = weight_sum = 0.0
            for _ in range(block_count):
                block = self.blocks[rng.randrange(block_count)]
                count += block[0]
                dr_sum += block[1]
                ips_sum += block[2]
                reward_sum += block[3]
                weight_sum += block[4]
            dr_samples.append(dr_sum / count)
            ips_samples.append(ips_sum / count)
            if weight_sum > 0.0:
                snips_samples.append(reward_sum / weight_sum)
            else:
                undefined_snips_replicate = True
        return {
            "dr_block_ci95_low": self._percentile(dr_samples, 0.025),
            "dr_block_ci95_high": self._percentile(dr_samples, 0.975),
            "ips_block_ci95_low": self._percentile(ips_samples, 0.025),
            "ips_block_ci95_high": self._percentile(ips_samples, 0.975),
            "snips_block_ci95_low": self._percentile(snips_samples, 0.025) if snips_samples and not undefined_snips_replicate else None,
            "snips_block_ci95_high": self._percentile(snips_samples, 0.975) if snips_samples else None,
        }

    def result(self, dataset: str) -> dict[str, int | float | str | None]:
        n = self.ips.count
        low, high = self.dr.ci95
        block_intervals = self._block_bootstrap(dataset)
        return {
            "dataset": dataset,
            "policy": self.name,
            "rows": n,
            "ips": self.ips.mean,
            "snips": self.snips_reward_sum / self.weight_sum if self.weight_sum > 0.0 else None,
            "dr": self.dr.mean,
            "dr_ci95_low": low,
            "dr_ci95_high": high,
            **block_intervals,
            "bootstrap_block_size": self.block_size,
            "bootstrap_blocks": len(self.blocks),
            "direct_method": self.direct.mean,
            "effective_sample_size": (
                self.weight_sum * self.weight_sum / self.weight_sq_sum
                if self.weight_sq_sum else 0.0
            ),
            "max_importance_weight": self.max_weight,
            "support_rate": self.support / n if n else 0.0,
            "supported_clicks": self.supported_clicks,
            "clipped_ips_20": self.clipped_reward_sum / n if n else 0.0,
            "clipped_snips_20": (
                self.clipped_reward_sum / self.clipped_weight_sum
                if self.clipped_weight_sum > 0.0 else None
            ),
        }



def paired_block_difference(
    target: OPEAccumulator,
    baseline: OPEAccumulator,
    dataset: str,
) -> dict[str, float | None]:
    """Paired temporal block-bootstrap CI for target-minus-baseline DR."""
    target._flush_block()
    baseline._flush_block()
    if len(target.blocks) != len(baseline.blocks) or not target.blocks:
        raise ValueError("Policies must have aligned non-empty temporal blocks.")
    if any(a[0] != b[0] for a, b in zip(target.blocks, baseline.blocks)):
        raise ValueError("Policy temporal blocks must have matching row counts.")
    observed = target.dr.mean - baseline.dr.mean
    if len(target.blocks) < 2:
        return {"estimate": observed, "ci95_low": None, "ci95_high": None}
    seed = 20261215 + sum(
        (index + 1) * ord(char)
        for index, char in enumerate(f"{dataset}|{target.name}-{baseline.name}")
    )
    rng = random.Random(seed)
    samples: list[float] = []
    block_count = len(target.blocks)
    for _ in range(target.bootstrap_replicates):
        count = 0
        difference_sum = 0.0
        for _ in range(block_count):
            index = rng.randrange(block_count)
            target_block = target.blocks[index]
            baseline_block = baseline.blocks[index]
            count += target_block[0]
            difference_sum += target_block[1] - baseline_block[1]
        samples.append(difference_sum / count)
    return {
        "estimate": observed,
        "ci95_low": OPEAccumulator._percentile(samples, 0.025),
        "ci95_high": OPEAccumulator._percentile(samples, 0.975),
    }


def find_member(archive: zipfile.ZipFile, behavior: str, filename: str) -> str:
    matches = []
    for name in archive.namelist():
        parts = name.strip("/").split("/")
        if behavior in parts and "all" in parts and parts[-1] == filename:
            matches.append(name)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {behavior}/all/{filename} in archive; found {matches[:5]}."
        )
    return matches[0]


def open_csv(archive: zipfile.ZipFile, member: str) -> tuple[TextIO, csv.DictReader]:
    text_file = io.TextIOWrapper(archive.open(member), encoding="utf-8", newline="")
    return text_file, csv.DictReader(text_file)


def load_item_context(archive: zipfile.ZipFile) -> list[dict[str, str]]:
    member = find_member(archive, "random", "item_context.csv")
    handle, reader = open_csv(archive, member)
    try:
        items = sorted(list(reader), key=lambda row: int(row["item_id"]))
    finally:
        handle.close()
    if not items or [int(row["item_id"]) for row in items] != list(range(len(items))):
        raise ValueError("Item context must contain contiguous item IDs starting at zero.")
    for item in items:
        for field in (ITEM_NUMERIC, *ITEM_CATEGORICAL):
            if field not in item or item[field] == "":
                raise ValueError(f"Missing item context field: {field}")
    return items


def event_stream(
    archive: zipfile.ZipFile,
    behavior: str,
    *,
    skip: int = 0,
    limit: int | None = None,
    n_actions: int = 80,
) -> Iterable[dict[str, str]]:
    member = find_member(archive, behavior, "all.csv")
    handle, reader = open_csv(archive, member)
    required = {
        "timestamp", "item_id", "position", "click", "propensity_score",
        *USER_FIELDS,
    }
    try:
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{member} is missing columns: {sorted(missing)}")
        affinity_fields = [f"{AFFINITY_PREFIX}{i}" for i in range(n_actions)]
        missing_affinity = set(affinity_fields) - set(reader.fieldnames or [])
        if missing_affinity:
            raise ValueError(f"{member} is missing affinity fields.")
        previous_timestamp = ""
        for index, row in enumerate(reader):
            timestamp = row.get("timestamp", "")
            if not timestamp:
                raise ValueError(f"Missing timestamp in {member} at row {index + 2}.")
            if previous_timestamp and timestamp < previous_timestamp:
                raise ValueError(f"{member} is not ordered chronologically.")
            previous_timestamp = timestamp
            if index < skip:
                continue
            if limit is not None and index >= skip + limit:
                break
            yield row
    finally:
        handle.close()


def validate_event(row: dict[str, str], n_actions: int) -> tuple[int, int, int, float]:
    try:
        action = int(row["item_id"])
        position = int(row["position"])
        reward = int(row["click"])
        propensity = float(row["propensity_score"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid logged event fields.") from exc
    if not 0 <= action < n_actions:
        raise ValueError("Logged action is outside the item catalogue.")
    if position not in (1, 2, 3):
        raise ValueError("Position must be 1, 2, or 3.")
    if reward not in (0, 1):
        raise ValueError("Click reward must be 0 or 1.")
    if not math.isfinite(propensity) or not 0 < propensity <= 1:
        raise ValueError("Logging propensity must be finite and in (0, 1].")
    return action, position, reward, propensity


def train_model(
    archive: zipfile.ZipFile,
    item_context: list[dict[str, str]],
    train_rows: int,
) -> tuple[ContextualRewardModel, AdaptiveDecisionEngine, int]:
    model = ContextualRewardModel()
    engine = AdaptiveDecisionEngine()
    trained = 0
    for row in event_stream(archive, "random", limit=train_rows, n_actions=len(item_context)):
        action, position, reward, _ = validate_event(row, len(item_context))
        predicted = model.update(row, action, position, item_context[action], reward)
        engine.observe(position, action, reward, predicted_reward=predicted)
        trained += 1
    if trained < 1:
        raise ValueError("No random-logging training events were read.")
    return model, engine, trained


def evaluate_stream(
    archive: zipfile.ZipFile,
    behavior: str,
    *,
    skip: int,
    limit: int,
    model: ContextualRewardModel,
    engine: AdaptiveDecisionEngine,
    item_context: list[dict[str, str]],
    epsilon: float = 0.1,
    block_size: int = 1_000,
    bootstrap_replicates: int = 2_000,
) -> list[dict[str, int | float | str | None]]:
    n_actions = len(item_context)
    policies = {
        name: OPEAccumulator(
            name, block_size=block_size,
            bootstrap_replicates=bootstrap_replicates,
        )
        for name in ("random", "contextual_greedy", "contextual_epsilon_greedy", "contextual_novara")
    }
    prepared_items = model.prepare_items(item_context)
    adaptive_policy = AdaptivePolicy(engine, exploration_floor=0.1)
    rows = 0
    for row in event_stream(archive, behavior, skip=skip, limit=limit, n_actions=n_actions):
        action, position, reward, logging_probability = validate_event(row, n_actions)
        q_values = model.score_all(row, position, item_context, prepared_items)
        greedy_action = max(range(n_actions), key=q_values.__getitem__)
        candidates = [
            Candidate(action=index, predicted_reward=q_values[index])
            for index in range(n_actions)
        ]
        novara_distribution = adaptive_policy.distribution(position, candidates)
        novara_probabilities = {
            item.action: item.probability for item in novara_distribution
        }
        novara_probability = novara_probabilities[action]
        novara_q = math.fsum(
            item.probability * q_values[item.action]
            for item in novara_distribution
        )
        mean_q = statistics.fmean(q_values)
        q_logged = q_values[action]

        probabilities = {
            "random": (1.0 / n_actions, mean_q),
            "contextual_greedy": (
                1.0 if action == greedy_action else 0.0,
                q_values[greedy_action],
            ),
            "contextual_epsilon_greedy": (
                epsilon / n_actions + (1.0 - epsilon if action == greedy_action else 0.0),
                epsilon * mean_q + (1.0 - epsilon) * q_values[greedy_action],
            ),
            "contextual_novara": (novara_probability, novara_q),
        }
        for name, (target_probability, q_policy) in probabilities.items():
            policies[name].add(
                probability=target_probability,
                logging_probability=logging_probability,
                reward=reward,
                q_logged=q_logged,
                q_policy=q_policy,
            )
        rows += 1
    if rows == 0:
        raise ValueError(f"No evaluation rows were read from {behavior}/all.")
    results = [acc.result(behavior) for acc in policies.values()]
    novara_result = next(row for row in results if row["policy"] == "contextual_novara")
    for baseline_name, suffix in (
        ("random", "random"),
        ("contextual_greedy", "greedy"),
    ):
        difference = paired_block_difference(
            policies["contextual_novara"], policies[baseline_name], behavior
        )
        novara_result[f"dr_diff_vs_{suffix}"] = difference["estimate"]
        novara_result[f"dr_diff_vs_{suffix}_ci95_low"] = difference["ci95_low"]
        novara_result[f"dr_diff_vs_{suffix}_ci95_high"] = difference["ci95_high"]
    return results


def run(
    archive_path: Path,
    *,
    train_rows: int,
    eval_rows: int,
    output: Path,
    block_size: int = 1_000,
    bootstrap_replicates: int = 2_000,
) -> list[dict[str, int | float | str]]:
    if train_rows < 1 or eval_rows < 1:
        raise ValueError("train_rows and eval_rows must be positive.")
    with zipfile.ZipFile(archive_path) as archive:
        items = load_item_context(archive)
        model, engine, trained = train_model(archive, items, train_rows)
        random_results = evaluate_stream(
            archive, "random", skip=train_rows, limit=eval_rows,
            model=model, engine=engine, item_context=items,
            block_size=block_size, bootstrap_replicates=bootstrap_replicates,
        )
        bts_results = evaluate_stream(
            archive, "bts", skip=0, limit=eval_rows,
            model=model, engine=engine, item_context=items,
            block_size=block_size, bootstrap_replicates=bootstrap_replicates,
        )
    results = random_results + bts_results
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(dict.fromkeys(
            field for row in results for field in row
        ))
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    metadata = {
        "training_behavior": "random",
        "requested_training_rows": train_rows,
        "training_rows": trained,
        "requested_random_holdout_rows": eval_rows,
        "random_holdout_rows": random_results[0]["rows"],
        "requested_bts_evaluation_rows": eval_rows,
        "bts_evaluation_rows": bts_results[0]["rows"],
        "arms": len(items),
        "model": "online logistic reward model + NOVARA action ranking",
        "ope_estimators": ["IPS", "SNIPS", "DR", "direct method", "clipped IPS/SNIPS"],
        "importance_weight_cap": 20.0,
        "temporal_block_bootstrap": {
            "method": "paired non-overlapping contiguous impression blocks",
            "block_size": block_size,
            "replicates": bootstrap_replicates,
            "seed": "deterministic per split and policy",
        },
        "note": (
            "Temporal block bootstrap accounts for local serial dependence at the "
            "chosen block length; it does not account for repeated-user clustering."
        ),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=500_000)
    parser.add_argument("--eval-rows", type=int, default=500_000)
    parser.add_argument("--output", type=Path, default=Path("open-bandit-contextual.csv"))
    parser.add_argument("--block-size", type=int, default=1_000)
    parser.add_argument("--bootstrap-replicates", type=int, default=2_000)
    args = parser.parse_args()
    results = run(
        args.zip, train_rows=args.train_rows,
        eval_rows=args.eval_rows, output=args.output,
        block_size=args.block_size,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    for row in results:
        print(
            f"{row['dataset']:8} {row['policy']:28} "
            f"DR={row['dr']:.5f} "
            f"[block CI {row['dr_block_ci95_low'] if row['dr_block_ci95_low'] is not None else 'NA'}, "
            f"{row['dr_block_ci95_high'] if row['dr_block_ci95_high'] is not None else 'NA'}] "
            f"SNIPS={row['snips'] if row['snips'] is not None else 'NA'} "
            f"ESS={row['effective_sample_size']:.0f} "
            f"max_w={row['max_importance_weight']:.2f}"
        )
    print(f"Results: {args.output} and {args.output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
