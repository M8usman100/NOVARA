"""Read-only monitoring wrapper for NOVARA decision and feedback operations."""
from __future__ import annotations

from collections import deque
from math import ceil, isfinite
from time import perf_counter_ns, time
from typing import Hashable, Iterable

from novara import AdaptiveDecisionEngine, Candidate, Decision


class NOVARAMonitor:
    """Measure real engine-call latency and retain bounded decision/reward history.

    The wrapped engine remains the source of truth. Metrics are observational;
    this wrapper does not alter rankings, rewards, or learning behavior.
    This class is not thread-safe.
    """

    def __init__(
        self,
        engine: AdaptiveDecisionEngine | None = None,
        *,
        history_limit: int = 1000,
    ) -> None:
        if isinstance(history_limit, bool) or not isinstance(history_limit, int):
            raise TypeError("history_limit must be an integer.")
        if history_limit < 1:
            raise ValueError("history_limit must be positive.")
        self.engine = engine if engine is not None else AdaptiveDecisionEngine()
        self._decisions: deque[dict[str, object]] = deque(maxlen=history_limit)
        self._rewards: deque[dict[str, object]] = deque(maxlen=history_limit)
        self._latencies: dict[str, deque[int]] = {
            "choose": deque(maxlen=history_limit),
            "observe": deque(maxlen=history_limit),
        }
        self._operation_counts = {"choose": 0, "observe": 0}
        self._operation_total_ns = {"choose": 0, "observe": 0}
        self._operation_max_ns = {"choose": 0, "observe": 0}
        self._error_count = 0
        self._reward_count = 0
        self._reward_mean = 0.0
        self._prediction_error_count = 0
        self._prediction_error_mean = 0.0

    def _finish_operation(self, operation: str, started: int, failed: bool) -> None:
        elapsed = perf_counter_ns() - started
        self._operation_counts[operation] += 1
        self._operation_total_ns[operation] += elapsed
        self._operation_max_ns[operation] = max(
            self._operation_max_ns[operation], elapsed
        )
        self._latencies[operation].append(elapsed)
        if failed:
            self._error_count += 1

    def choose(
        self,
        context: Hashable,
        candidates: Iterable[Candidate],
        *,
        budget: float | None = None,
    ) -> Decision:
        started = perf_counter_ns()
        failed = False
        try:
            decision = self.engine.choose(context, candidates, budget=budget)
            self._decisions.append({
                "timestamp": time(),
                "context": context,
                "action": decision.action,
                "score": decision.score,
                "predicted_reward": decision.predicted_reward,
            })
            return decision
        except Exception:
            failed = True
            raise
        finally:
            self._finish_operation("choose", started, failed)

    def observe(
        self,
        context: Hashable,
        action: Hashable,
        reward: float,
        *,
        predicted_reward: float | None = None,
    ) -> None:
        started = perf_counter_ns()
        failed = False
        try:
            reward_value = AdaptiveDecisionEngine._number(reward, "reward")
            prediction_value = (
                AdaptiveDecisionEngine._number(predicted_reward, "predicted_reward")
                if predicted_reward is not None else None
            )
            error = (
                reward_value - prediction_value
                if prediction_value is not None else None
            )
            if error is not None and not isfinite(error):
                raise ValueError("Prediction error must be finite.")

            count = self._reward_count + 1
            mean = self._reward_mean + (reward_value - self._reward_mean) / count
            if not isfinite(mean):
                raise ValueError("Reward metric would overflow.")
            error_count = self._prediction_error_count
            error_mean = self._prediction_error_mean
            if error is not None:
                error_count += 1
                error_mean += (error - error_mean) / error_count
                if not isfinite(error_mean):
                    raise ValueError("Prediction-error metric would overflow.")

            # Update the engine only after all monitor-side calculations validate.
            self.engine.observe(
                context, action, reward_value, predicted_reward=prediction_value
            )
            self._reward_count = count
            self._reward_mean = mean
            self._prediction_error_count = error_count
            self._prediction_error_mean = error_mean
            self._rewards.append({
                "timestamp": time(),
                "context": context,
                "action": action,
                "reward": reward_value,
                "prediction_error": error,
            })
        except Exception:
            failed = True
            raise
        finally:
            self._finish_operation("observe", started, failed)

    @staticmethod
    def _latency_summary(
        samples: deque[int], count: int, total_ns: int, max_ns: int
    ) -> dict[str, float | int | None]:
        ordered = sorted(samples)
        p95 = ordered[max(0, ceil(0.95 * len(ordered)) - 1)] if ordered else None
        return {
            "count": count,
            "mean_ms": total_ns / count / 1_000_000 if count else None,
            "max_ms": max_ns / 1_000_000 if count else None,
            "p95_ms": p95 / 1_000_000 if p95 is not None else None,
            "sample_count": len(samples),
        }

    def report(self) -> dict[str, object]:
        """Return a snapshot; calling report does not change engine or metrics."""
        return {
            "health": "ok" if self._error_count == 0 else "degraded",
            "errors": self._error_count,
            "operations": {
                name: self._latency_summary(
                    self._latencies[name],
                    self._operation_counts[name],
                    self._operation_total_ns[name],
                    self._operation_max_ns[name],
                )
                for name in ("choose", "observe")
            },
            "learning": {
                "observations": self._reward_count,
                "mean_reward": self._reward_mean if self._reward_count else None,
                "prediction_error_count": self._prediction_error_count,
                "mean_prediction_error": (
                    self._prediction_error_mean
                    if self._prediction_error_count else None
                ),
            },
            "decision_history": tuple(dict(item) for item in self._decisions),
            "reward_history": tuple(dict(item) for item in self._rewards),
        }
