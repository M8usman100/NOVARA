"""Offline replay evaluation on the public Open Bandit Dataset.

This evaluator uses only the dataset's uniformly-random logging split. It
implements rejection-sampling replay: a target policy is updated only when
its chosen item matches the logged item. This is not IPS and must not be used
with non-uniform logging propensities.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Iterable

from benchmarks.runner import POLICY_FACTORIES

POLICY_NAMES = ("random", "greedy", "epsilon_greedy", "ucb1", "novara")


def validate_events(
    events: Iterable[dict[str, str]],
    n_actions: int,
) -> list[dict[str, str | int | float]]:
    if isinstance(n_actions, bool) or not isinstance(n_actions, int) or n_actions < 2:
        raise ValueError("n_actions must be an integer of at least 2.")

    validated: list[dict[str, str | int | float]] = []
    expected_propensity = 1.0 / n_actions
    for line, row in enumerate(events, start=2):
        try:
            action = int(row["item_id"])
            position = int(row["position"])
            reward = int(row["click"])
            propensity = float(row["propensity_score"])
            timestamp = row["timestamp"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid or missing field at CSV line {line}.") from exc

        if not 0 <= action < n_actions:
            raise ValueError(f"item_id out of range at CSV line {line}.")
        if position not in (1, 2, 3):
            raise ValueError(f"position must be 1, 2, or 3 at CSV line {line}.")
        if reward not in (0, 1):
            raise ValueError(f"click must be 0 or 1 at CSV line {line}.")
        if not math.isfinite(propensity) or not math.isclose(
            propensity, expected_propensity, rel_tol=1e-6, abs_tol=1e-9
        ):
            raise ValueError(
                "Rejection replay requires uniform logging with propensity "
                f"1/{n_actions}; invalid propensity at CSV line {line}."
            )
        if not timestamp:
            raise ValueError(f"timestamp is required at CSV line {line}.")

        validated.append({
            "timestamp": timestamp,
            "item_id": action,
            "position": position,
            "click": reward,
            "propensity_score": propensity,
        })

    if not validated:
        raise ValueError("The logged dataset is empty.")
    validated.sort(key=lambda event: str(event["timestamp"]))
    return validated


def load_events(path: Path, n_actions: int, max_rows: int | None = None):
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "item_id", "position", "click", "propensity_score"}
        if not required.issubset(reader.fieldnames or []):
            missing = ", ".join(sorted(required - set(reader.fieldnames or [])))
            raise ValueError(f"CSV is missing required columns: {missing}")
        rows = []
        for row in reader:
            rows.append(row)
            if max_rows is not None and len(rows) >= max_rows:
                break
    return validate_events(rows, n_actions)


def replay(
    events: list[dict[str, str | int | float]],
    n_actions: int,
    seed: int = 2026,
) -> list[dict[str, int | float | str]]:
    factories = dict(POLICY_FACTORIES)
    policies = {
        name: {
            position: factories[name](
                n_actions,
                random.Random(seed ^ (position * 0x9E3779B1)),
            )
            for position in (1, 2, 3)
        }
        for name in POLICY_NAMES
    }
    accepted = {name: 0 for name in POLICY_NAMES}
    clicks = {name: 0 for name in POLICY_NAMES}

    for event in events:
        action = int(event["item_id"])
        position = int(event["position"])
        reward = float(event["click"])
        for name in POLICY_NAMES:
            policy = policies[name][position]
            chosen = policy.select()
            if chosen == action:
                accepted[name] += 1
                clicks[name] += int(reward)
                policy.update(action, reward)

    logged_click_rate = sum(int(event["click"]) for event in events) / len(events)
    results = []
    for name in POLICY_NAMES:
        matches = accepted[name]
        results.append({
            "policy": name,
            "logged_rows": len(events),
            "accepted_matches": matches,
            "acceptance_rate": matches / len(events),
            "accepted_clicks": clicks[name],
            "estimated_click_rate": clicks[name] / matches if matches else "",
            "logged_behavior_click_rate": logged_click_rate,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--n-actions", type=int, default=80)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("open-bandit-replay.csv"))
    args = parser.parse_args()

    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be positive.")
    events = load_events(args.csv, args.n_actions, args.max_rows)
    results = replay(events, args.n_actions, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print(f"Validated {len(events)} uniformly logged events.")
    for row in results:
        estimate = row["estimated_click_rate"]
        print(
            f"{row['policy']:16} matches={row['accepted_matches']:5} "
            f"acceptance={row['acceptance_rate']:.4%} "
            f"click_rate={estimate}"
        )
    print(f"Results written to: {args.output}")


if __name__ == "__main__":
    main()
