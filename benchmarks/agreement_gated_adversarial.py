"""Adversarial, paired-seed stress tests for agreement-gated context transfer.

This is a research benchmark, not a production policy. Positive regret
differences mean transfer is worse than the unchanged NOVARA engine.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

from novara import AdaptiveDecisionEngine, Candidate
from benchmarks.agreement_gated_transfer import AgreementGatedContextPolicy


@dataclass(frozen=True)
class Case:
    name: str
    donor_a: tuple[float, float]
    donor_b: tuple[float, float]
    target_before: tuple[float, float]
    target_after: tuple[float, float] | None = None
    shift_fraction: float = 0.5


def cases() -> tuple[Case, ...]:
    aligned = (0.15, 0.85)
    opposite = (0.85, 0.15)
    return (
        Case("aligned_stationary", aligned, aligned, aligned),
        # Two donors share the same wrong prior: agreement cannot prove
        # target similarity, even when donor observations are independent.
        Case("correlated_systematic_bias", aligned, aligned, opposite),
        Case("abrupt_target_reversal", aligned, aligned, aligned, opposite),
        # The donor margin is below the configured 0.10 gate threshold.
        Case("weak_donor_margin", (0.46, 0.54), (0.46, 0.54), (0.46, 0.54)),
        Case("donor_disagreement", aligned, opposite, opposite),
    )


def means_for(case: Case, context: str, step: int, horizon: int):
    if context == "donor_a":
        return case.donor_a
    if context == "donor_b":
        return case.donor_b
    if context == "target":
        if case.target_after is not None and step >= int(horizon * case.shift_fraction):
            return case.target_after
        return case.target_before
    return (0.55, 0.45)


def run_trial(case: Case, policy_name: str, seed: int, horizon: int) -> dict:
    groups = {
        "donor_a": "shared", "donor_b": "shared",
        "target": "shared", "isolated": "isolated",
    }
    engine = AdaptiveDecisionEngine()
    policy = AgreementGatedContextPolicy(
        groups, target_contexts=("target",), engine=engine
    ) if policy_name == "gated" else None
    if policy_name not in ("legacy", "gated"):
        raise ValueError(f"Unknown policy: {policy_name}")

    rng = random.Random(seed)
    contexts = ("donor_a", "donor_b", "target", "isolated")
    total_regret = target_regret = post_shift_regret = 0.0
    target_steps = post_shift_steps = 0
    shift_at = int(horizon * case.shift_fraction)
    for step in range(horizon):
        context = contexts[step % len(contexts)]
        means = means_for(case, context, step, horizon)
        candidates = (Candidate(0, 0.5), Candidate(1, 0.5))
        decision = (
            engine.choose(context, candidates) if policy is None
            else policy.choose(context, candidates)
        )
        action = int(decision.action)
        reward = float(rng.random() < means[action])
        regret = max(means) - means[action]
        total_regret += regret
        if context == "target":
            target_regret += regret
            target_steps += 1
            if case.target_after is not None and step >= shift_at:
                post_shift_regret += regret
                post_shift_steps += 1
        if policy is None:
            engine.observe(context, action, reward)
        else:
            policy.update(context, action, reward)

    return {
        "scenario": case.name, "policy": policy_name, "seed": seed,
        "total_regret": total_regret,
        "target_regret": target_regret,
        "post_shift_target_regret": post_shift_regret,
        "target_steps": target_steps, "post_shift_target_steps": post_shift_steps,
    }


def paired_summary(rows: list[dict]) -> list[dict]:
    by_key = {
        (r["scenario"], r["policy"], int(r["seed"])): r for r in rows
    }
    result = []
    for scenario in sorted({r["scenario"] for r in rows}):
        seeds = sorted(
            seed for name, policy, seed in by_key
            if name == scenario and policy == "legacy"
            and (scenario, "gated", seed) in by_key
        )
        for metric in ("total_regret", "target_regret", "post_shift_target_regret"):
            diffs = [
                float(by_key[(scenario, "gated", seed)][metric]) -
                float(by_key[(scenario, "legacy", seed)][metric])
                for seed in seeds
            ]
            mean = statistics.fmean(diffs)
            se = statistics.stdev(diffs) / math.sqrt(len(diffs))
            result.append({
                "scenario": scenario, "metric": metric,
                "paired_seeds": len(seeds), "gated_minus_legacy": mean,
                "ci95_low": mean - 1.96 * se,
                "ci95_high": mean + 1.96 * se,
            })
    return result


def run_benchmarks(seeds: int, horizon: int, output: Path) -> list[dict]:
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 2:
        raise ValueError("seeds must be an integer >= 2")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 100:
        raise ValueError("horizon must be an integer >= 100")
    rows = [
        run_trial(case, policy, seed, horizon)
        for case in cases()
        for seed in range(seeds)
        for policy in ("legacy", "gated")
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, data in (
        (output, rows),
        (output.with_name("agreement-gated-adversarial-paired.csv"),
         paired_summary(rows)),
    ):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--horizon", type=int, default=4000)
    parser.add_argument(
        "--output", type=Path,
        default=Path("benchmark-results/agreement-gated-adversarial.csv"),
    )
    args = parser.parse_args()
    rows = run_benchmarks(args.seeds, args.horizon, args.output)
    for item in paired_summary(rows):
        print(
            f"{item['scenario']:28} {item['metric']:26} "
            f"diff={item['gated_minus_legacy']:+.3f} "
            f"95% CI=[{item['ci95_low']:+.3f}, {item['ci95_high']:+.3f}]"
        )


if __name__ == "__main__":
    main()
