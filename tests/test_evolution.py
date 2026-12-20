import unittest
from novara_evolution import EngineConfig
from benchmarks.evolution import _mean_ci, candidate_configs, run_evolution

class SafeEvolutionTests(unittest.TestCase):
    def test_engine_config_reuses_engine_validation(self):
        with self.assertRaises(ValueError): EngineConfig(exploration=-1)
        with self.assertRaises(ValueError): EngineConfig(peer_weight=float("nan"))
    def test_candidate_generation_is_deterministic_and_bounded(self):
        configs = candidate_configs()
        self.assertEqual(configs, candidate_configs())
        self.assertIn(EngineConfig(), configs)
        self.assertEqual(len(configs), 17)
        for config in configs: config.build_engine()
    def test_evolution_is_reproducible_and_never_auto_adopts(self):
        first = run_evolution(seeds=2, horizon=30)
        second = run_evolution(seeds=2, horizon=30)
        self.assertEqual(first, second)
        self.assertFalse(first["automatic_adoption"])
        self.assertTrue(first["requires_human_approval"])
        self.assertEqual(len(first["heldout"]["per_scenario"]), 6)
        self.assertEqual(first["candidate_count"], 17)
        self.assertEqual(first["heldout"]["aggregate_paired_seeds"], 2)
    def test_small_sample_uses_student_t_interval(self):
        mean, low, high = _mean_ci([1.0, 2.0])
        self.assertEqual(mean, 1.5)
        self.assertLess(low, -4.8)
        self.assertGreater(high, 7.8)
    def test_small_seed_and_horizon_are_rejected(self):
        with self.assertRaises(ValueError): run_evolution(seeds=1, horizon=30)
        with self.assertRaises(ValueError): run_evolution(seeds=2, horizon=10)

if __name__ == "__main__": unittest.main()
