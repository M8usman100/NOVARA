import tempfile
import unittest
from pathlib import Path

from benchmarks.open_bandit import load_events, replay, validate_events


def sample_events():
    return [
        {"timestamp": "2020-01-01T00:00:02Z", "item_id": "1", "position": "1", "click": "1", "propensity_score": "0.5"},
        {"timestamp": "2020-01-01T00:00:01Z", "item_id": "0", "position": "2", "click": "0", "propensity_score": "0.5"},
        {"timestamp": "2020-01-01T00:00:03Z", "item_id": "1", "position": "3", "click": "0", "propensity_score": "0.5"},
    ]


class OpenBanditReplayTests(unittest.TestCase):
    def test_validates_uniform_propensity_and_sorts_chronologically(self):
        events = validate_events(sample_events(), n_actions=2)
        self.assertEqual([event["item_id"] for event in events], [0, 1, 1])

    def test_rejects_nonuniform_logging_propensity(self):
        rows = sample_events()
        rows[0]["propensity_score"] = "0.25"
        with self.assertRaisesRegex(ValueError, "uniform logging"):
            validate_events(rows, n_actions=2)

    def test_rejects_invalid_action_and_reward(self):
        rows = sample_events()
        rows[0]["item_id"] = "2"
        with self.assertRaisesRegex(ValueError, "item_id out of range"):
            validate_events(rows, n_actions=2)
        rows = sample_events()
        rows[0]["click"] = "2"
        with self.assertRaisesRegex(ValueError, "click must be 0 or 1"):
            validate_events(rows, n_actions=2)

    def test_replay_is_reproducible_and_reports_acceptance(self):
        events = validate_events(sample_events(), n_actions=2)
        first = replay(events, n_actions=2, seed=17)
        second = replay(events, n_actions=2, seed=17)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        for row in first:
            self.assertLessEqual(row["accepted_matches"], row["logged_rows"])
            self.assertGreaterEqual(row["acceptance_rate"], 0.0)
            self.assertLessEqual(row["acceptance_rate"], 1.0)

    def test_load_events_checks_columns_and_max_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            path.write_text(
                "timestamp,item_id,position,click,propensity_score\n"
                "2020-01-01T00:00:01Z,0,1,1,0.5\n"
                "2020-01-01T00:00:02Z,1,2,0,0.5\n",
                encoding="utf-8",
            )
            events = load_events(path, n_actions=2, max_rows=1)
            self.assertEqual(len(events), 1)


if __name__ == "__main__":
    unittest.main()
