import unittest
from benchmarks.search_learning import run_benchmark

class SearchLearningBenchmarkTests(unittest.TestCase):
    def test_benchmark_is_reproducible(self):
        first = run_benchmark(seeds=3, horizon=40)
        second = run_benchmark(seeds=3, horizon=40)
        self.assertEqual(first, second)
        self.assertFalse(first["automatic_adoption"])
        self.assertEqual(len(first["per_seed"]), 3)

    def test_benchmark_reports_paired_baselines_and_valid_intervals(self):
        result = run_benchmark(seeds=4, horizon=60)
        summary = result["summary"]
        for name in ("bm25_top", "random", "novara", "novara_minus_bm25", "novara_minus_random"):
            self.assertLessEqual(summary[name]["ci95_lower"], summary[name]["mean"])
            self.assertGreaterEqual(summary[name]["ci95_upper"], summary[name]["mean"])
        self.assertIn("novara_first_quarter_mean", summary)
        self.assertIn("novara_last_quarter_mean", summary)

    def test_invalid_benchmark_parameters_are_rejected(self):
        for kwargs in ({"seeds": 1, "horizon": 20}, {"seeds": 2, "horizon": 1}, {"seeds": True, "horizon": 20}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_benchmark(**kwargs)

if __name__ == "__main__":
    unittest.main()
