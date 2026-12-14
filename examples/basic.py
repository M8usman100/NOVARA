from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from novara import AdaptiveDecisionEngine, Candidate

engine = AdaptiveDecisionEngine()
actions = [
    Candidate("route-a", predicted_reward=0.55, cost=0.8),
    Candidate("route-b", predicted_reward=0.52, cost=0.4),
    Candidate("route-c", predicted_reward=0.48, cost=0.2),
]

for step in range(10):
    decision = engine.choose("demo", actions, budget=0.8)
    # Replace this simulated feedback with the real measured outcome.
    observed_reward = {
        "route-a": 0.6,
        "route-b": 0.75,
        "route-c": 0.5,
    }[decision.action]
    engine.observe(
        "demo", decision.action, observed_reward,
        predicted_reward=next(
            item.predicted_reward for item in actions
            if item.action == decision.action
        ),
    )
    print(step, decision.action, round(decision.score, 4), observed_reward)
