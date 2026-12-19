from copy import deepcopy
import unittest

from agents import QLearningAgent, RandomAgent
from training import Session, evaluate


class TrainingTests(unittest.TestCase):
    def test_credit_goes_to_chosen_action_after_slip(self):
        a = QLearningAgent(1, alpha=1, gamma=0.9)
        a.q[0][3] = 1
        a.q[4][2] = 0.5
        run = Session(a, seed=42, learn=True, epsilon=0, limit=1)
        self.assertEqual(run.advance(), (0, 3, 1, 4, 0))
        self.assertEqual(a.q[0][:3], [0, 0, 0])
        self.assertAlmostEqual(a.q[0][3], 0.45)
        self.assertEqual(run.outcome, "timeout")

    def test_shaping_keeps_raw_score(self):
        a = QLearningAgent(3, alpha=1)
        a.q[0][3] = a.q[1][1] = 1
        run = Session(a, learn=True, slippery=False, shaped=True, epsilon=0)
        result = run.run(1)[0]
        self.assertEqual((result.reward, result.learning_return), (0, -1.01))
        self.assertEqual(a.q[1][1], -1)

    def test_frozen_evaluation(self):
        a = QLearningAgent(42)
        run = Session(a, learn=True, slippery=False)
        run.run(1500)
        before = deepcopy(a.q), a.rng.getstate()
        records = evaluate(a, 20, slippery=False)
        self.assertTrue(all(r.steps == 6 and r.reward == 1 for r in records))
        self.assertEqual(before, (a.q, a.rng.getstate()))
        self.assertEqual(evaluate(RandomAgent(), 30), evaluate(RandomAgent(), 30))

    def test_limits(self):
        with self.assertRaises(ValueError):
            Session(RandomAgent(), limit=0)
        with self.assertRaises(ValueError):
            evaluate(RandomAgent(), 0)
        with self.assertRaises(TypeError):
            Session(RandomAgent(), learn=True)
