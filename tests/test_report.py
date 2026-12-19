import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from training import Session, evaluate
from agents import QLearningAgent
from visualization import report, rates, tile


class ReportTests(unittest.TestCase):
    def test_report_and_last_partial_block(self):
        a = QLearningAgent(5)
        history = Session(a, learn=True).run(5)
        self.assertEqual(list(rates(history, 2))[-1], sum(e.reward for e in history[-2:])/2)
        self.assertEqual(tile(15, a)[1], "Goal")
        with TemporaryDirectory() as d:
            path = Path(d) / "report.svg"
            report(path, a, history, evaluate(a, 2), True, False)
            self.assertEqual(len(ElementTree.parse(path).findall(".//{*}rect")), 20)
