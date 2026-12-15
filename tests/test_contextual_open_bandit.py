import tempfile
import unittest
import zipfile
from pathlib import Path

from benchmarks.contextual_open_bandit import (
    ContextualRewardModel,
    OPEAccumulator,
    evaluate_stream,
    load_item_context,
    paired_block_difference,
    run,
    validate_event,
)
from novara import AdaptiveDecisionEngine


ITEMS = [
    {"item_id": "0", "item_feature_0": "-0.5", "item_feature_1": "a", "item_feature_2": "x", "item_feature_3": "m"},
    {"item_id": "1", "item_feature_0": "0.8", "item_feature_1": "b", "item_feature_2": "y", "item_feature_3": "n"},
]


def event(action, reward, propensity="0.5", timestamp="2020-01-01T00:00:00Z"):
    row = {
        "timestamp": timestamp, "item_id": str(action), "position": "1",
        "click": str(reward), "propensity_score": propensity,
        "user_feature_0": "u0", "user_feature_1": "u1",
        "user_feature_2": "u2", "user_feature_3": "u3",
        "user-item_affinity_0": "0.0", "user-item_affinity_1": "1.0",
    }
    return row


class ContextualOpenBanditTests(unittest.TestCase):
    def test_validates_logging_propensity(self):
        self.assertEqual(validate_event(event(0, 1), 2), (0, 1, 1, 0.5))
        with self.assertRaisesRegex(ValueError, "propensity"):
            validate_event(event(0, 1, "0"), 2)

    def test_model_learns_positive_and_negative_signal(self):
        model = ContextualRewardModel()
        positive = event(1, 1)
        negative = event(0, 0)
        for _ in range(100):
            model.update(positive, 1, 1, ITEMS[1], 1)
            model.update(negative, 0, 1, ITEMS[0], 0)
        self.assertGreater(
            model.predict(positive, 1, 1, ITEMS[1]),
            model.predict(negative, 0, 1, ITEMS[0]),
        )

    def test_precomputed_context_scores_match_single_action_predictions(self):
        model = ContextualRewardModel()
        row = event(1, 1)
        for _ in range(10):
            model.update(row, 1, 1, ITEMS[1], 1)
            model.update(row, 0, 1, ITEMS[0], 0)
        prepared = model.prepare_items(ITEMS)
        scores = model.score_all(row, 1, ITEMS, prepared)
        for action, item in enumerate(ITEMS):
            self.assertAlmostEqual(
                scores[action], model.predict(row, action, 1, item)
            )

    def test_ope_accumulator_calculates_ips_snips_and_dr(self):
        acc = OPEAccumulator("test")
        acc.add(
            probability=1.0, logging_probability=0.5, reward=1,
            q_logged=0.2, q_policy=0.3,
        )
        result = acc.result("random")
        self.assertEqual(result["ips"], 2.0)
        self.assertEqual(result["snips"], 1.0)
        self.assertAlmostEqual(result["dr"], 1.9)
        self.assertEqual(result["effective_sample_size"], 1.0)

    def test_temporal_block_bootstrap_is_deterministic_and_reports_intervals(self):
        def build():
            acc = OPEAccumulator(
                "bootstrap-test", block_size=2, bootstrap_replicates=200
            )
            for reward in (0, 1, 0, 1, 1, 1, 0, 0):
                acc.add(
                    probability=1.0,
                    logging_probability=1.0,
                    reward=reward,
                    q_logged=0.5,
                    q_policy=0.5,
                )
            return acc.result("random")

        first = build()
        second = build()
        self.assertEqual(first["dr_block_ci95_low"], second["dr_block_ci95_low"])
        self.assertEqual(first["dr_block_ci95_high"], second["dr_block_ci95_high"])
        self.assertLessEqual(
            first["dr_block_ci95_low"], first["dr_block_ci95_high"]
        )
        self.assertEqual(first["bootstrap_block_size"], 2)
        self.assertEqual(first["bootstrap_blocks"], 4)

    def test_paired_block_bootstrap_compares_policies_on_same_time_blocks(self):
        target = OPEAccumulator(
            "target", block_size=2, bootstrap_replicates=200
        )
        baseline = OPEAccumulator(
            "baseline", block_size=2, bootstrap_replicates=200
        )
        for reward in (1, 1, 0, 0, 1, 1, 0, 0):
            target.add(
                probability=1.0, logging_probability=1.0, reward=reward,
                q_logged=0.5, q_policy=0.5,
            )
            baseline.add(
                probability=1.0, logging_probability=1.0, reward=0,
                q_logged=0.5, q_policy=0.5,
            )
        result = paired_block_difference(target, baseline, "random")
        self.assertAlmostEqual(result["estimate"], 0.5)
        self.assertLessEqual(result["ci95_low"], result["ci95_high"])

    def test_single_bootstrap_block_has_undefined_intervals(self):
        acc = OPEAccumulator(
            "single-block", block_size=10, bootstrap_replicates=100
        )
        for _ in range(3):
            acc.add(
                probability=1.0, logging_probability=1.0, reward=1,
                q_logged=0.5, q_policy=0.5,
            )
        result = acc.result("random")
        self.assertIsNone(result["dr_block_ci95_low"])
        self.assertIsNone(result["dr_block_ci95_high"])
        self.assertIsNone(result["ips_block_ci95_low"])
        self.assertIsNone(result["snips_block_ci95_low"])

    def test_undefined_snips_is_none_when_policy_has_no_support(self):
        acc = OPEAccumulator("unsupported")
        acc.add(
            probability=0.0, logging_probability=1.0, reward=1,
            q_logged=0.5, q_policy=0.5,
        )
        result = acc.result("random")
        self.assertIsNone(result["snips"])
        self.assertIsNone(result["clipped_snips_20"])

    def test_paired_bootstrap_ci_undefined_with_one_block(self):
        target = OPEAccumulator("target", block_size=10, bootstrap_replicates=100)
        baseline = OPEAccumulator("baseline", block_size=10, bootstrap_replicates=100)
        for _ in range(3):
            for acc in (target, baseline):
                acc.add(
                    probability=1.0, logging_probability=1.0, reward=1,
                    q_logged=0.5, q_policy=0.5,
                )
        result = paired_block_difference(target, baseline, "random")
        self.assertIsNone(result["ci95_low"])
        self.assertIsNone(result["ci95_high"])

    def test_full_pipeline_streams_zip_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "obd.zip"
            output = Path(directory) / "results.csv"
            with zipfile.ZipFile(archive_path, "w") as archive:
                item_csv = (
                    ",item_id,item_feature_0,item_feature_1,item_feature_2,item_feature_3\n"
                    "0,0,-0.5,a,x,m\n1,1,0.8,b,y,n\n"
                )
                archive.writestr("obd/random/all/item_context.csv", item_csv)
                header = [
                    "timestamp", "item_id", "position", "click", "propensity_score",
                    "user_feature_0", "user_feature_1", "user_feature_2", "user_feature_3",
                    "user-item_affinity_0", "user-item_affinity_1",
                ]
                rows = [
                    event(0, 0, "0.5", "2020-01-01T00:00:01Z"),
                    event(1, 1, "0.5", "2020-01-01T00:00:02Z"),
                    event(1, 1, "0.5", "2020-01-01T00:00:03Z"),
                    event(0, 0, "0.5", "2020-01-01T00:00:04Z"),
                ]
                for behavior in ("random", "bts"):
                    import io
                    stream = io.StringIO()
                    writer = __import__("csv").DictWriter(stream, fieldnames=header)
                    writer.writeheader()
                    for row in (rows if behavior == "random" else rows[:1]):
                        writer.writerow(row)
                    archive.writestr(f"obd/{behavior}/all/all.csv", stream.getvalue())
            results = run(archive_path, train_rows=2, eval_rows=2, output=output)
            self.assertEqual(len(results), 8)
            self.assertTrue(output.exists())
            self.assertTrue(output.with_suffix(".json").exists())
            self.assertTrue(all(row["rows"] == 2 for row in results if row["dataset"] == "random"))
            self.assertTrue(all(row["rows"] == 1 for row in results if row["dataset"] == "bts"))
            import json
            metadata = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(metadata["requested_bts_evaluation_rows"], 2)
            self.assertEqual(metadata["bts_evaluation_rows"], 1)
            novara_rows = [
                row for row in results if row["policy"] == "contextual_novara"
            ]
            self.assertTrue(all(row["support_rate"] == 1.0 for row in novara_rows))

    def test_item_context_loader_checks_contiguous_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "obd.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(
                    "obd/random/all/item_context.csv",
                    ",item_id,item_feature_0,item_feature_1,item_feature_2,item_feature_3\n"
                    "0,0,0,a,b,c\n1,2,0,d,e,f\n",
                )
                with self.assertRaisesRegex(ValueError, "contiguous"):
                    load_item_context(archive)


if __name__ == "__main__":
    unittest.main()
