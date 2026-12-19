"""One transition loop for training, evaluation and interactive playback."""

from copy import deepcopy
from dataclasses import dataclass

from agents import QLearningAgent
from environment import FrozenLakeEnvironment as Lake


@dataclass(frozen=True)
class Episode:
    number: int
    epsilon: float
    steps: int
    outcome: str
    reward: int
    learning_return: float


class Session:
    def __init__(self, agent, *, slippery=True, seed=43, learn=False,
                 epsilon=1.0, decay=0.999, limit=100, shaped=False):
        if limit < 1 or not 0 <= epsilon <= 1 or not 0 <= decay <= 1:
            raise ValueError("Use a positive limit and epsilon and decay in [0, 1].")
        if learn and not isinstance(agent, QLearningAgent):
            raise TypeError("Learning requires a QLearningAgent.")
        self.agent = agent
        self.env = Lake(slippery, seed)
        self.learn = learn
        self.initial, self.decay = epsilon, decay
        self.limit, self.shaped = limit, shaped
        self.history = []
        self.begin()

    def begin(self):
        self.env.reset()
        self.steps = 0
        self.total = 0.0
        self.outcome = ""
        self.epsilon = 0.0
        if self.learn:
            floor = min(self.initial, 0.05)
            self.epsilon = max(floor, self.initial * self.decay ** len(self.history))

    def advance(self):
        if self.outcome:
            self.begin()
        state = self.env.state
        if isinstance(self.agent, QLearningAgent):
            chosen = self.agent.select_action(state, self.epsilon)
        else:
            chosen = self.agent.select_action(state)
        nxt, reward, done = self.env.step(chosen)
        signal = reward
        if self.shaped and self.learn and not reward:
            signal = -1 if done else -0.01
        if self.learn:
            # Credit the intended action, even if the ice changed the movement.
            self.agent.update(state, chosen, signal, nxt, done)
        self.steps += 1
        self.total += signal
        if done:
            self.outcome = "goal" if reward else "hole"
        elif self.steps >= self.limit:
            self.outcome = "timeout"
        if self.outcome:
            self.history.append(Episode(len(self.history) + 1, self.epsilon,
                                        self.steps, self.outcome, reward, self.total))
        return state, chosen, self.env.actual_action, nxt, reward

    def run(self, episodes):
        if episodes < 1:
            raise ValueError("Episodes must be positive.")
        target = len(self.history) + episodes
        while len(self.history) < target:
            self.advance()
        return self.history


def evaluate(agent, episodes=1000, *, slippery=True, seed=10042, limit=100):
    """Use fresh independent random streams without changing the training agent."""
    frozen = deepcopy(agent)
    frozen.rng.seed(seed)
    return Session(frozen, slippery=slippery, seed=seed + 1, limit=limit).run(episodes)
