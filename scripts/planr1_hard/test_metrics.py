"""Offline tests for nuPlan report validation and K0/K20 scenario pairing."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import r1_metrics as metrics
else:
    import r1_metrics as metrics


class MetricsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tables = {}
        self.csv = self.root / "out" / "paired.csv"
        mock = patch.object(metrics, "_rows", side_effect=self.tables.__getitem__)
        mock.start()
        self.addCleanup(mock.stop)

    def fixture(self, scores, mode="NR", planner="planr1_il", metric=0.75):
        run = self.root / planner / mode / str(len(scores))
        folder = run / "aggregator_metric"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (metrics.CHALLENGE[mode] + "_metrics.parquet")
        path.touch()
        tokens = [f"{i:016x}" for i in range(len(scores))]
        common = dict(planner_name=planner, aggregator_type="weighted_average")
        runners, details = [], []
        for i, token in enumerate(tokens):
            log = f"log,{len(scores) - i}"
            runners.append(dict(scenario_name=token, log_name=log, planner_name=planner, succeeded=True))
            details.append(dict(common, scenario=token, log_name=log, score=scores[i],
                                **dict.fromkeys(metrics.METRICS.values(), metric)))
        summary = dict(common, scenario="turn", log_name=None, score=0.99)
        final = dict(common, scenario="final_score", log_name=None,
                     num_scenarios=len(tokens), score=sum(scores) / len(scores))
        self.tables[run / "runner_report.parquet"] = runners[::-1]
        self.tables[path] = [summary] + details + [final]
        return (run, mode, tokens[::-1], planner), runners, details, final

    def test_smoke_and_hard_nr_both_planners(self):
        for n in (1, 272):
            for planner in ("planr1_il", "planr1_il_score"):
                with self.subTest(n=n, mode="NR", planner=planner):
                    args, runners, _, _ = self.fixture([0.5] * n, "NR", planner)
                    result = metrics.evaluate(*args)
                    self.assertEqual(result["matched_scenarios"], n)
                    self.assertEqual(result["failures"], 0)
                    self.assertEqual(result["score"], 50)
                    self.assertEqual(result["zero_count"], 0)
                    self.assertEqual(result["pairs"], [[r["log_name"], r["scenario_name"]] for r in runners])
                    labels = ["NC", "DAC", "Prog", "TTC", "Comfort", "Route", "DDC", "Speed"]
                    self.assertEqual(result["submetrics"], dict.fromkeys(labels, 75.0))
                    self.assertEqual(result["details"][args[2][0]],
                                     dict(log_name="log,1", score=50, **dict.fromkeys(labels, 75.0)))

    def test_reject_wrong_challenge_or_planners(self):
        args, _, _, _ = self.fixture([0.25])
        run, _, tokens, planner = args
        with self.assertRaises(ValueError):
            metrics.evaluate(run, "R", tokens, planner)
        for other in ("flow_drive", "planr1_planner", "planr1_il_score"):
            with self.assertRaises(ValueError):
                metrics.evaluate(run, "NR", tokens, other)
        nr = next((run / "aggregator_metric").glob("*.parquet"))
        reactive = nr.with_name("closed_loop_reactive_agents_metrics.parquet")
        nr.rename(reactive)
        self.tables[reactive] = self.tables[nr]
        with self.assertRaises(ValueError):
            metrics.evaluate(*args)

    def test_reject_corrupt_inputs(self):
        args, runners, rows, final = self.fixture([0, 0.5, 1])
        for row, key, value in [
            (runners[0], "succeeded", False),
            (runners[0], "succeeded", "False"),
            (runners[1], "scenario_name", runners[0]["scenario_name"]),
            (runners[1], "log_name", "wrong-log"),
            (runners[1], "planner_name", "planr1_il_score"),
            (rows[0], "scenario", "wrong-token"),
            (rows[0], "aggregator_type", "other"),
            (rows[0], "score", float("nan")),
            (rows[0], "score", -0.1),
            (rows[0], "score", 1.1),
            (final, "num_scenarios", 2),
            (final, "score", 0.81),
            (final, "planner_name", "wrong"),
        ] + [(rows[0], field, None) for field in metrics.METRICS.values()]:
            with self.subTest(key=key, value=value), patch.dict(row, {key: value}):
                with self.assertRaises(ValueError):
                    metrics.evaluate(*args)

    def test_missing_or_ambiguous_data(self):
        args, _, _, final = self.fixture([0.0, 1.0])
        run, mode, tokens, planner = args
        for changes in (("R", tokens, planner), (mode, tokens, "bad"), (mode, [], planner),
                        (mode, tokens * 2, planner), (mode, tokens[:1], planner)):
            with self.assertRaises(ValueError):
                metrics.evaluate(run, *changes)
        path = next((run / "aggregator_metric").glob("*.parquet"))
        runner = run / "runner_report.parquet"
        for key, replacement in [(path, self.tables[path][:-1]), (path, self.tables[path] + [final]),
                                 (runner, self.tables[runner][:-1]), (path, self.tables[path][2:])]:
            with patch.dict(self.tables, {key: replacement}), self.assertRaises(ValueError):
                metrics.evaluate(*args)
        (path.parent / "another.parquet").touch()
        with self.assertRaises(ValueError):
            metrics.evaluate(*args)

    def test_paired(self):
        k0 = metrics.evaluate(*self.fixture([0, 1, 0.25, 0.75, 0.25])[0])
        k20 = metrics.evaluate(*self.fixture([0.5, 0, 0.5, 0.5, 0.25], "NR", "planr1_il_score", 1)[0])
        # Simulate reloading a run with different dictionary order.
        k20["details"] = dict(reversed(list(k20["details"].items())))
        result = metrics.paired(json.loads(json.dumps(k0)), k20, self.csv)
        self.assertEqual(result, dict(k0=45, k20=35, delta=-10, improved=2, worse=2, tied=1,
                                      new_zero=1, rescued_zero=1,
                                      delta_submetrics=dict.fromkeys(metrics.METRICS, 25.0)))
        with self.csv.open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual([[r["log_name"], r["scenario_token"]] for r in rows], k0["pairs"])
        self.assertEqual([float(r["delta"]) for r in rows], [50, -100, 25, -25, 0])
        for key in metrics.METRICS:
            self.assertEqual([float(rows[0][key + suffix]) for suffix in ("_k0", "_k20", "_delta")],
                             [75, 100, 25])

    def test_reject_mismatched_pairs_without_writing(self):
        k0 = metrics.evaluate(*self.fixture([0, 1])[0])
        k20 = metrics.evaluate(*self.fixture([0, 1], "NR", "planr1_il_score")[0])
        for replacement in (dict(mode="R"), dict(planner="planr1_il"), dict(pairs=[]),
                            dict(details={}), dict(score=30), dict(failures=1)):
            with patch.dict(k20, replacement), self.assertRaises(ValueError):
                metrics.paired(k0, k20, self.csv)
        # A run can be internally valid yet have different logs on the same tokens.
        k20["details"][k20["pairs"][0][1]]["log_name"] = "different"
        k20["pairs"][0][0] = "different"
        with self.assertRaises(ValueError):
            metrics.paired(k0, k20, self.csv)
        self.assertFalse(self.csv.exists())


if __name__ == "__main__":
    unittest.main()
