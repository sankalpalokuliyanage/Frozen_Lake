import unittest

from environment import FrozenLakeEnvironment


class LakeTests(unittest.TestCase):
    def setUp(self):
        self.lake = FrozenLakeEnvironment(slippery=False)

    def test_board_and_edges(self):
        e = self.lake
        self.assertEqual(e.render().splitlines(), ["R . . .", ". H . H", ". . . H", "H . . G"])
        for action in (e.UP, e.LEFT):
            self.assertEqual(e.step(action), (0, 0, False))
        for _ in range(3):
            e.step(e.RIGHT)
        self.assertEqual(e.step(e.RIGHT), (3, 0, False))

    def test_goal_and_reset(self):
        e = self.lake
        for action, state in zip([e.DOWN, e.DOWN, e.RIGHT, e.RIGHT, e.DOWN], [4, 8, 9, 10, 14]):
            self.assertEqual(e.step(action), (state, 0, False))
        self.assertEqual(e.step(e.RIGHT), (15, 1, True))
        with self.assertRaises(RuntimeError):
            e.step(e.LEFT)
        self.assertEqual(e.reset(), 0)
        self.assertFalse(e.done)
        self.assertIsNone(e.actual_action)
        self.assertIsNone(e.last_action)

    def test_every_hole_ends_the_episode(self):
        e = self.lake
        for hole, route in [(5, "DR"), (7, "RRRD"), (11, "DDRRR"), (12, "DDD")]:
            e.reset()
            for move in route:
                result = e.step(e.DOWN if move == "D" else e.RIGHT)
            self.assertEqual(result, (hole, 0, True))
            with self.assertRaises(RuntimeError):
                e.step(e.UP)

    def test_slip_directions(self):
        e = FrozenLakeEnvironment()
        for action, opposite in [(e.UP, e.DOWN), (e.DOWN, e.UP), (e.LEFT, e.RIGHT), (e.RIGHT, e.LEFT)]:
            self.assertCountEqual(e.directions(action), set(range(4)) - {opposite})
            self.assertEqual(self.lake.directions(action), (action,))

    def test_seeded_slips_at_corner(self):
        def attempts():
            e = FrozenLakeEnvironment(seed=42)
            results = []
            for _ in range(60):
                e.reset()
                state, reward, done = e.step(e.RIGHT)
                self.assertEqual((e.last_action, reward, done), (e.RIGHT, 0, False))
                results.append((e.actual_action, state))
            return results

        moves = attempts()
        self.assertEqual(moves, attempts())
        e = self.lake
        self.assertEqual(set(moves), {(e.RIGHT, 1), (e.UP, 0), (e.DOWN, 4)})

    def test_invalid_actions(self):
        for action in (True, 1.0, "right"):
            with self.assertRaises(TypeError):
                self.lake.step(action)
        for action in (-1, 4):
            with self.assertRaises(ValueError):
                self.lake.step(action)
        self.assertEqual(self.lake.state, 0)
        self.assertIsNone(self.lake.last_action)
