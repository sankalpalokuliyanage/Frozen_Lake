import unittest

from experiments import trial


class ExperimentTests(unittest.TestCase):
    def test_outcomes_are_disjoint_and_repeatable(self):
        for policy in ("random", "sparse", "shaped"):
            run = trial(40, True, policy, 50, 100)
            self.assertAlmostEqual(sum(run[:3]), 1)
            self.assertTrue(1 <= run[3] <= 100)
            self.assertEqual(run, trial(40, True, policy, 50, 100))
