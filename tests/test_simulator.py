import tkinter as tk
import unittest

from simulator import Lab


class SimulatorTests(unittest.TestCase):
    def test_controls(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            if "display" in str(exc):
                self.skipTest(str(exc))
            raise
        root.withdraw()
        self.addCleanup(root.destroy)
        lab = Lab(root)
        lab.toggle()
        self.assertIsNotNone(lab.timer)
        lab.pause()
        lab.batch()
        lab.pause()
        self.assertEqual(len(lab.training.history), 250)
        lab.mode.set("Greedy test")
        lab.switch()
        lab.single()
        self.assertEqual(lab.session.steps, 1)
        self.assertIsNot(lab.session.agent, lab.training.agent)
        lab.mode.set("Random")
        lab.switch()
        lab.single()
        lab.slip.set(False)
        lab.reset()
        self.assertFalse(lab.session.env.slippery)
        self.assertFalse(lab.training.history)
