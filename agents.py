"""Policies choose intended actions. The environment handles slipping."""

from random import Random

from environment import FrozenLakeEnvironment as Lake


class RandomAgent:
    """Sample every direction with the same probability, regardless of state."""

    def __init__(self, seed=None):
        self.rng = Random(seed)

    def select_action(self, state):
        return self.rng.randrange(Lake.num_actions)


class QLearningAgent(RandomAgent):
    """One row per tile, one column per intended direction."""

    def __init__(self, seed=None, alpha=0.08, gamma=0.99):
        super().__init__(seed)
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("Require 0 < alpha <= 1 and 0 <= gamma <= 1.")
        self.alpha = alpha
        self.gamma = gamma
        self.q = [[0.0] * Lake.num_actions for _ in range(Lake.num_states)]

    def best_actions(self, state):
        row = self.q[state]
        best = max(row)
        return [action for action, value in enumerate(row) if value == best]

    def select_action(self, state, epsilon=0.0):
        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be in [0, 1].")
        if self.rng.random() < epsilon:
            return super().select_action(state)
        return self.rng.choice(self.best_actions(state))

    def update(self, state, action, reward, next_state, done):
        target = reward
        if not done:
            target += self.gamma * max(self.q[next_state])
        old = self.q[state][action]
        self.q[state][action] = old + self.alpha * (target - old)
