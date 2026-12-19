import unittest

from agents import RandomAgent


class AgentTests(unittest.TestCase):
    def test_seed_and_actions(self):
        a, b = RandomAgent(7), RandomAgent(7)
        actions = [a.select_action(0) for _ in range(100)]
        self.assertEqual(actions, [b.select_action(1) for _ in actions])
        self.assertEqual(set(actions), set(range(4)))
