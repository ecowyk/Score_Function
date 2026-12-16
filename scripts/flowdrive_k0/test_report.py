"""Exercise report validation with decoded parquet fixtures, without nuPlan or GPUs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import report
else:
    import report


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        (self.run / "aggregator_metric").mkdir()
        self.tokens = [f"{i:016x}" for i in range(272)]
        self.runner, self.details = [], []
        common = dict(planner_name="flow_drive", aggregator_type="weighted_average")
        for i, token in enumerate(self.tokens):
            log = f"log_{271 - i:03d}"
            self.runner.append(dict(planner_name="flow_drive", succeeded=True,
                                    log_name=log, scenario_name=token))
            self.details.append(dict(common, scenario=token, log_name=log, score=(i % 2),
                                     **dict.fromkeys(report.METRICS.values(), 0.75)))
        self.summary = dict(common, scenario="turn", log_name=None, score=0.5)
        self.final = dict(common, scenario="final_score", log_name=None,
                          score=0.5, num_scenarios=272)
        self.aggregate = self.details[::-1] + [self.summary, self.final]
        self.path = self.run / "aggregator_metric" / "closed_loop_nonreactive_agents_metrics.parquet"
        self.path.touch()
        mock = patch.object(report, "_rows", side_effect=self.read)
        mock.start()
        self.addCleanup(mock.stop)

    def read(self, path):
        return {self.run / "runner_report.parquet": self.runner, self.path: self.aggregate}[path]

    def test_full(self):
        for mode, target in (("NR", 77.86), ("R", 73.09)):
            self.path = self.path.rename(self.path.with_name(report.CHALLENGE[mode] + ".parquet"))
            result = report.evaluate(self.run, mode, self.tokens[::-1])
            self.assertEqual(result["score"], 50.0)
            self.assertEqual(result["paper_score"], target)
            self.assertAlmostEqual(result["delta_vs_paper"], 50 - target)
            self.assertEqual(result["matched_scenarios"], 272)
            self.assertEqual(result["failures"], 0)
            self.assertEqual(result["zero_count"], 136)
            self.assertEqual(result["submetrics"], dict.fromkeys(
                ["NC", "DAC", "Prog", "TTC", "Comfort", "Route", "DDC", "Speed"], 75.0))
            self.assertEqual(result["pairs"], [[r["log_name"], r["scenario_name"]] for r in self.runner])

    def test_smoke(self):
        self.runner = self.runner[1:2]
        self.final.update(num_scenarios=1, score=1.0)
        self.aggregate = [self.details[1], self.final]
        result = report.evaluate(self.run, "NR", self.tokens[1:2])
        self.assertEqual(result["score"], 100.0)
        self.assertIsNone(result["paper_score"])
        self.assertIsNone(result["delta_vs_paper"])

    def test_reject_corruption(self):
        for row, key, value in [
            (self.runner[1], "succeeded", False),
            (self.runner[1], "succeeded", "False"),
            (self.runner[1], "scenario_name", self.tokens[0]),
            (self.runner[1], "log_name", "wrong-log"),
            (self.runner[1], "planner_name", "other"),
            (self.details[0], "scenario", "wrong-token"),
            (self.details[0], "aggregator_type", "other"),
            (self.details[0], "score", float("nan")),
            (self.details[0], "score", -0.1),
            (self.final, "num_scenarios", 271),
            (self.final, "score", 0.81),
            (self.final, "planner_name", "other"),
        ] + [(self.details[0], metric, None) for metric in report.METRICS.values()]:
            with self.subTest(key=key, value=value), patch.dict(row, {key: value}):
                with self.assertRaises(ValueError):
                    report.evaluate(self.run, "NR", self.tokens)

    def test_reject_incomplete_or_ambiguous_runs(self):
        for mode, tokens in (("R", self.tokens), ("NR", self.tokens[:-1]),
                             ("NR", [self.tokens[0]] * 272), ("bad", self.tokens)):
            with self.assertRaises(ValueError):
                report.evaluate(self.run, mode, tokens)
        for obj, key, rows in [(self, "runner", self.runner[:-1]),
                               (self, "aggregate", self.aggregate[:-1]),
                               (self, "aggregate", self.aggregate[1:]),
                               (self, "aggregate", self.aggregate + [self.final])]:
            with patch.object(obj, key, rows), self.assertRaises(ValueError):
                report.evaluate(self.run, "NR", self.tokens)
        (self.path.parent / "extra.parquet").touch()
        with self.assertRaises(ValueError):
            report.evaluate(self.run, "NR", self.tokens)


if __name__ == "__main__":
    unittest.main()
