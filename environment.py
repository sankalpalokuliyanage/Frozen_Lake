"""A 4x4 frozen lake with row-major state IDs and optional sideways slips."""

from numbers import Integral
from random import Random


class FrozenLakeEnvironment:
    """Choose a direction, then let the ice determine the actual move."""

    ROWS = COLS = 4
    START = 0
    GOAL = 15
    HOLES = frozenset({5, 7, 11, 12})
    UP, DOWN, LEFT, RIGHT = range(4)
    MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
    num_states = ROWS * COLS
    num_actions = len(MOVES)

    def __init__(self, slippery=True, seed=None):
        self.slippery = slippery
        self.rng = Random(seed)
        self.reset()

    def reset(self) -> int:
        """Begin another episode without restarting the random sequence."""
        self.state = self.START
        self.last_action = None
        self.actual_action = None
        return self.state

    @property
    def done(self) -> bool:
        return self.state == self.GOAL or self.state in self.HOLES

    def directions(self, action: int) -> tuple[int, ...]:
        """Return equally likely directions before applying the lake boundary."""
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("Action must be an integer.")
        if not 0 <= action < self.num_actions:
            raise ValueError("Choose UP (0), DOWN (1), LEFT (2) or RIGHT (3).")
        if not self.slippery:
            return (action,)
        if action in (self.UP, self.DOWN):
            return action, self.LEFT, self.RIGHT
        return action, self.UP, self.DOWN

    def step(self, action: int) -> tuple[int, int, bool]:
        """Return (next_state, reward, done). Only reaching the goal earns 1."""
        if self.done:
            raise RuntimeError("Episode finished. Call reset() before moving again.")

        choices = self.directions(action)
        self.last_action = action
        self.actual_action = self.rng.choice(choices) if self.slippery else action
        dr, dc = self.MOVES[self.actual_action]
        row, col = divmod(self.state, self.COLS)
        row += dr
        col += dc
        # A direction pointing off the lake keeps its probability but moves nowhere.
        if 0 <= row < self.ROWS and 0 <= col < self.COLS:
            self.state = row * self.COLS + col
        return self.state, int(self.state == self.GOAL), self.done

    def render(self) -> str:
        """R marks the robot, H a hole, G the goal and . safe ice."""
        tiles = ["."] * self.num_states
        for hole in self.HOLES:
            tiles[hole] = "H"
        tiles[self.GOAL] = "G"
        tiles[self.state] = "R"
        return "\n".join(
            " ".join(tiles[i:i + self.COLS])
            for i in range(0, self.num_states, self.COLS)
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-slip", action="store_true", help="Always move as requested.")
    parser.add_argument("--seed", type=int, help="Repeat the same sequence of slips.")
    args = parser.parse_args()
    lake = FrozenLakeEnvironment(slippery=not args.no_slip, seed=args.seed)
    keys = {"w": lake.UP, "s": lake.DOWN, "a": lake.LEFT, "d": lake.RIGHT}
    names = ("Up", "Down", "Left", "Right")
    print("R = robot, H = hole, G = goal, . = ice")
    print(lake.render())
    while True:
        try:
            key = input("W/A/S/D to move, R to reset, Q to quit: ").strip().lower()
        except EOFError:
            break
        if key == "q":
            break
        if key == "r":
            lake.reset()
        elif key in keys and not lake.done:
            previous = lake.state
            state, reward, done = lake.step(keys[key])
            blocked = " (edge, stayed in place)" if state == previous else ""
            print(f"Chosen: {names[lake.last_action]} | Actual: {names[lake.actual_action]}{blocked}")
            print(f"State: {state} | Reward: {reward}")
            if done:
                print("Goal reached!" if reward else "Fell into a hole!")
        else:
            print("Press R to restart." if lake.done else "Unknown key.")
            continue
        print(lake.render())
