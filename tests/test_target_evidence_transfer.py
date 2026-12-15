import unittest

from benchmarks.target_evidence_transfer import TargetEvidenceTransferPolicy
from novara import AdaptiveDecisionEngine, Candidate


class TargetEvidenceTransferTests(unittest.TestCase):
    def setUp(self):
        self.groups = {"d1": "g", "d2": "g", "target": "g", "other": "x"}

    @staticmethod
    def train(policy, context, winner, count=80):
        for i in range(count):
            action = i % 2
            policy.update(context, action, float(action == winner))

    def test_cold_target_never_receives_donor_transfer(self):
        policy = TargetEvidenceTransferPolicy(self.groups, target_contexts=("target",))
        self.train(policy, "d1", 1)
        self.train(policy, "d2", 1)
        candidates = [Candidate(0, .5), Candidate(1, .5)]
        expected = AdaptiveDecisionEngine().choose("target", candidates)
        self.assertEqual(policy.choose("target", candidates), expected)

    def test_target_evidence_vetoes_misleading_donor_consensus(self):
        policy = TargetEvidenceTransferPolicy(self.groups, target_contexts=("target",))
        self.train(policy, "d1", 1)
        self.train(policy, "d2", 1)
        self.train(policy, "target", 0)
        candidates = [Candidate(0, .5), Candidate(1, .5)]
        decision = policy.choose("target", candidates)
        self.assertEqual(decision.action, 0)

    def test_matching_target_allows_only_small_transfer(self):
        policy = TargetEvidenceTransferPolicy(self.groups, target_contexts=("target",))
        self.train(policy, "d1", 1)
        self.train(policy, "d2", 1)
        self.train(policy, "target", 1)
        candidates = [Candidate(0, .5), Candidate(1, .5)]
        decision = policy.choose("target", candidates)
        self.assertEqual(decision.action, 1)

    def test_transfer_weight_decreases_with_local_evidence(self):
        policy = TargetEvidenceTransferPolicy(self.groups, target_contexts=("target",))
        for i in range(80):
            policy.update("d1", i % 2, 0.4 if i % 2 == 0 else 0.6)
            policy.update("d2", i % 2, 0.4 if i % 2 == 0 else 0.6)
            policy.update("target", i % 2, 0.2 if i % 2 == 0 else 0.8)
        first = policy._transfer_means("target", [0, 1])
        for i in range(400):
            policy.update("target", i % 2, 0.2 if i % 2 == 0 else 0.8)
        later = policy._transfer_means("target", [0, 1])
        self.assertGreater(0.8 - first[1], 0.8 - later[1])

    def test_zero_margin_does_not_treat_ties_as_consensus(self):
        policy = TargetEvidenceTransferPolicy(
            self.groups, target_contexts=("target",), min_margin=0.0
        )
        self.train(policy, "d1", 1)
        self.train(policy, "d2", 1)
        for _ in range(80):
            policy.update("target", 0, 0.5)
            policy.update("target", 1, 0.5)
        self.assertIsNone(policy._transfer_means("target", [0, 1]))

    def test_opposing_donors_block_transfer(self):
        policy = TargetEvidenceTransferPolicy(self.groups, target_contexts=("target",))
        self.train(policy, "d1", 1)
        self.train(policy, "d2", 0)
        self.train(policy, "target", 0)
        self.assertIsNone(policy._transfer_means("target", [0, 1]))

    def test_recipient_contexts_are_not_donors(self):
        groups = {"d1": "g", "d2": "g", "target": "g", "target2": "g"}
        policy = TargetEvidenceTransferPolicy(groups, target_contexts=("target", "target2"))
        self.train(policy, "d1", 1)
        self.train(policy, "d2", 1)
        self.train(policy, "target", 1)
        self.train(policy, "target2", 1)
        self.assertIsNotNone(policy._transfer_means("target", [0, 1]))

    def test_donor_context_does_not_receive_transfer(self):
        policy = TargetEvidenceTransferPolicy(self.groups, target_contexts=("target",))
        self.train(policy, "d1", 1)
        self.train(policy, "d2", 1)
        candidates = [Candidate(0, .5), Candidate(1, .5)]
        expected = policy.engine.choose("d1", candidates)
        self.assertEqual(policy.choose("d1", candidates), expected)

    def test_invalid_reward_rejected(self):
        policy = TargetEvidenceTransferPolicy(self.groups, target_contexts=("target",))
        with self.assertRaises(ValueError):
            policy.update("target", 0, 1.1)

    def test_candidate_validation_is_preserved_when_transfer_is_active(self):
        policy = TargetEvidenceTransferPolicy(self.groups, target_contexts=("target",))
        self.train(policy, "d1", 1)
        self.train(policy, "d2", 1)
        self.train(policy, "target", 1)
        with self.assertRaises(ValueError):
            policy.choose("target", [Candidate(0, float("nan")), Candidate(1, .5)])
        with self.assertRaises(ValueError):
            policy.choose("target", [Candidate(0, .5, -1), Candidate(1, .5)])

    def test_unknown_context_rejected(self):
        policy = TargetEvidenceTransferPolicy(self.groups, target_contexts=("target",))
        with self.assertRaises(KeyError):
            policy.choose("unknown", [Candidate(0, .5)])


if __name__ == "__main__":
    unittest.main()
