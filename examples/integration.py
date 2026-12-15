"""End-to-end example: select, persist, execute, reconcile, and recover."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from novara import AdaptiveDecisionEngine, Candidate, Decision
from novara_monitor import NOVARAMonitor
from novara_storage import SQLiteExperienceStore


def run_once(
    store: SQLiteExperienceStore,
    monitor: NOVARAMonitor,
    context: str,
    candidates: Iterable[Candidate],
    execute: Callable[[str, str], float],
) -> tuple[str, Decision, float]:
    """Run one decision; pass its durable ID to the executor as an idempotency key."""
    options = list(candidates)
    decision = monitor.choose(context, options)
    original_prediction = next(
        item.predicted_reward for item in options
        if item.action == decision.action
    )
    decision_id = store.record_decision(
        context, decision, predicted_reward=original_prediction
    )
    reward = execute(decision.action, decision_id)
    store.record_feedback(decision_id, reward)
    monitor.observe(
        context, decision.action, reward,
        predicted_reward=original_prediction,
    )
    return decision_id, decision, reward


def reconcile_pending(
    store: SQLiteExperienceStore,
    monitor: NOVARAMonitor,
    lookup_reward: Callable[[str], float | None],
    *,
    limit: int = 100,
) -> dict[str, list[str]]:
    """Attach confirmed external outcomes; leave unknown outcomes pending.

    lookup_reward must return a measured reward only when the external system
    confirms completion for that decision ID. Return None for unknown,
    running, or unconfirmed operations. Run reconciliation serially per store
    and monitor; this helper does not provide cross-process locking.
    """
    reconciled: list[str] = []
    unresolved: list[str] = []
    for pending in store.pending_decisions(limit=limit):
        decision_id = str(pending["decision_id"])
        reward = lookup_reward(decision_id)
        if reward is None:
            unresolved.append(decision_id)
            continue
        store.record_feedback(decision_id, reward)
        monitor.observe(
            pending["context"], pending["action"], reward,
            predicted_reward=pending["predicted_reward"],
        )
        reconciled.append(decision_id)
    return {"reconciled": reconciled, "unresolved": unresolved}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", default="novara-demo.sqlite3",
        help="SQLite database path (default: ./novara-demo.sqlite3)",
    )
    args = parser.parse_args()
    store = SQLiteExperienceStore(args.db)
    engine = store.load_engine(engine=AdaptiveDecisionEngine())
    monitor = NOVARAMonitor(engine, history_limit=100)
    candidates = [
        Candidate("route-a", predicted_reward=0.60, cost=1.0),
        Candidate("route-b", predicted_reward=0.55, cost=0.5),
    ]
    measured_outcomes = {"route-a": 0.72, "route-b": 0.64}
    decision_id, decision, reward = run_once(
        store, monitor, "demo-context", candidates,
        execute=lambda action, idempotency_key: measured_outcomes[action],
    )
    print("decision_id:", decision_id)
    print("selected_action:", decision.action)
    print("measured_reward:", reward)
    print("monitor_health:", monitor.report()["health"])
    print("persisted_observations:", store.count())
    recovered = store.load_engine(engine=AdaptiveDecisionEngine())
    print("recovered_action_count:", recovered.report(
        "demo-context", decision.action
    )["count"])


if __name__ == "__main__":
    main()
