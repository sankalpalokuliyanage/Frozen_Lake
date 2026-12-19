"""Policies choose intended actions. The environment handles slipping."""

from random import Random

from environment import FrozenLakeEnvironment as Lake


class RandomAgent:
    """Sample every direction with the same probability, regardless of state."""

    def __init__(self, seed=None):
        self.rng = Random(seed)

    def select_action(self, state):
        return self.rng.randrange(Lake.num_actions)
