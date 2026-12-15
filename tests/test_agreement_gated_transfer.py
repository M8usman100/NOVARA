import unittest

from benchmarks.agreement_gated_transfer import AgreementGatedContextPolicy
from novara import AdaptiveDecisionEngine, Candidate


class AgreementGateTests(unittest.TestCase):
    def setUp(self):
        self.groups = {"a": "g", "b": "g", "target": "g", "other": "x"}

    def _train(self, policy, context, means, count=40):
        for index in range(count):
            action = index % 2
            policy.update(context, action, float(action == means))

    def test_agreeing_donors_enable_transfer(self):
        policy = AgreementGatedContextPolicy(self.groups, target_contexts=("target",))
        self._train(policy, "a", 1)
        self._train(policy, "b", 1)
        decision = policy.choose("target", [Candidate(0, .5), Candidate(1, .5)])
        self.assertEqual(decision.action, 1)

    def test_opposing_donors_block_transfer(self):
        policy = AgreementGatedContextPolicy(self.groups, target_contexts=("target",))
        self._train(policy, "a", 1)
        self._train(policy, "b", 0)
        expected = AdaptiveDecisionEngine().choose(
            "target", [Candidate(0, .5), Candidate(1, .5)]
        )
        actual = policy.choose("target", [Candidate(0, .5), Candidate(1, .5)])
        self.assertEqual(actual, expected)

    def test_each_action_needs_minimum_donor_evidence(self):
        policy = AgreementGatedContextPolicy(self.groups, target_contexts=("target",))
        for _ in range(40):
            policy.update("a", 1, 1.0)
            policy.update("b", 1, 1.0)
        expected = AdaptiveDecisionEngine().choose(
            "target", [Candidate(0, .5), Candidate(1, .5)]
        )
        self.assertEqual(
            policy.choose("target", [Candidate(0, .5), Candidate(1, .5)]),
            expected,
        )

    def test_dissenting_donor_does_not_dilute_consensus(self):
        groups = {"a": "g", "b": "g", "c": "g", "target": "g"}
        policy = AgreementGatedContextPolicy(groups, target_contexts=("target",))
        self._train(policy, "a", 1)
        self._train(policy, "b", 1)
        self._train(policy, "c", 0)
        decision = policy.choose(
            "target", [Candidate(0, .5), Candidate(1, .5)]
        )
        self.assertEqual(decision.action, 1)

    def test_recipient_contexts_are_never_used_as_donors(self):
        groups = {"a": "g", "target": "g", "target2": "g"}
        policy = AgreementGatedContextPolicy(
            groups, target_contexts=("target", "target2")
        )
        self._train(policy, "a", 1)
        self._train(policy, "target2", 1)
        expected = AdaptiveDecisionEngine().choose(
            "target", [Candidate(0, .5), Candidate(1, .5)]
        )
        self.assertEqual(
            policy.choose("target", [Candidate(0, .5), Candidate(1, .5)]),
            expected,
        )

    def test_donor_contexts_never_receive_transfer(self):
        policy = AgreementGatedContextPolicy(
            self.groups, target_contexts=("target",)
        )
        self._train(policy, "a", 1)
        self._train(policy, "b", 1)
        candidates = [Candidate(0, .5), Candidate(1, .5)]
        expected = policy.engine.choose("a", candidates)
        actual = policy.choose("a", candidates)
        self.assertEqual(actual, expected)

    def test_one_donor_is_insufficient(self):
        policy = AgreementGatedContextPolicy(self.groups, target_contexts=("target",))
        self._train(policy, "a", 1)
        expected = AdaptiveDecisionEngine().choose(
            "target", [Candidate(0, .5), Candidate(1, .5)]
        )
        self.assertEqual(
            policy.choose("target", [Candidate(0, .5), Candidate(1, .5)]),
            expected,
        )

    def test_unrelated_contexts_do_not_transfer(self):
        policy = AgreementGatedContextPolicy(self.groups, target_contexts=("target",))
        self._train(policy, "a", 1)
        self._train(policy, "b", 1)
        expected = AdaptiveDecisionEngine().choose(
            "other", [Candidate(0, .5), Candidate(1, .5)]
        )
        self.assertEqual(
            policy.choose("other", [Candidate(0, .5), Candidate(1, .5)]),
            expected,
        )

    def test_reward_range_and_unknown_context_validation(self):
        policy = AgreementGatedContextPolicy(self.groups, target_contexts=("target",))
        with self.assertRaises(ValueError):
            policy.update("a", 0, 1.1)
        with self.assertRaises(KeyError):
            policy.choose("missing", [Candidate(0, .5)])

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            AgreementGatedContextPolicy(self.groups, target_contexts=("target",), min_donor_observations=0)
        with self.assertRaises(ValueError):
            AgreementGatedContextPolicy(self.groups, target_contexts=("target",), max_transfer_weight=1.1)


if __name__ == "__main__":
    unittest.main()
