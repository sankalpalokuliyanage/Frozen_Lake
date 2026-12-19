import unittest

from agents import QLearningAgent, RandomAgent


class AgentTests(unittest.TestCase):
    def test_seed_and_actions(self):
        a, b = RandomAgent(7), RandomAgent(7)
        actions = [a.select_action(0) for _ in range(100)]
        self.assertEqual(actions, [b.select_action(1) for _ in actions])
        self.assertEqual(set(actions), set(range(4)))

    def test_targets_and_table(self):
        a = QLearningAgent(alpha=0.5, gamma=0.9)
        self.assertEqual(len(a.q), 16)
        a.q[15][0] = 20
        a.update(14, 3, 1, 15, True)
        self.assertEqual(a.q[14], [0, 0, 0, 0.5])
        a.update(13, 3, 0, 14, False)
        self.assertAlmostEqual(a.q[13][3], 0.225)
        self.assertEqual(a.select_action(13), 3)
        a.update(13, 3, 0, 12, True)
        self.assertAlmostEqual(a.q[13][3], 0.1125)

    def test_exploration_and_validation(self):
        a = QLearningAgent(5)
        a.q[0][2] = 1
        self.assertEqual({a.select_action(0, 1) for _ in range(100)}, set(range(4)))
        for args in (dict(alpha=0), dict(gamma=2)):
            with self.assertRaises(ValueError):
                QLearningAgent(**args)
        with self.assertRaises(ValueError):
            a.select_action(0, -1)
