"""Offline measured-K0 pair and seed aggregation tests."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "flowdrive_matrix"), str(HERE.parents[1])]
import seed_results as results
from fd_metrics import METRICS, PLANNERS


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def arms(k0, gated, ungated=None, mode="NR"):
    data = {}
    for name, scores in zip(results.ARMS, (k0, gated, ungated)):
        if scores is None:
            continue
        metrics = dict.fromkeys(METRICS, 75.0)
        details = {str(i): dict(metrics, log_name="log,1", score=x) for i, x in enumerate(scores)}
        info = dict(mode=mode, planner=PLANNERS[int(name != "k0")], failures=0, details=details,
                    matched_scenarios=len(scores), score=sum(scores) / len(scores),
                    pairs=[["log,1", t] for t in sorted(details)], submetrics=metrics,
                    skip_rate=.25 if name == "gated" else .0)
        data[name] = (Path("runs") / name, info, dict.fromkeys(details, "b" * 64))
    return data


class ResultsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.key = "random_NR"
        self.folder = self.root / "pairs" / self.key / "520"

    def test_raw_mismatch_flag_and_signs(self):
        states = arms([0, 60, 30], [60, 0, 60], [30, 15, 60])
        states["gated"][2]["0"] = "c" * 64
        states["ungated"][2]["0"] = "a" * 64
        stream = io.StringIO()
        with redirect_stdout(stream):
            rec = results.make_record(self.root, self.key, 520, states)
            good = results.make_record(self.root, self.key, 1520, arms([71]*3, [67]*3, [77]*3))
            report = results.summarize(self.root, [rec, good])
            results.display(report)
        self.assertIn("WARNING", stream.getvalue())
        self.assertEqual((rec["k0"], rec["gated"], rec["ungated"]), (30, 40, 35))
        self.assertEqual((rec["gated_delta"], rec["ungated_delta"], rec["gated_minus_ungated"]), (10, 5, 5))
        self.assertEqual((rec["gated_new_zero"], rec["gated_rescued_zero"]), (1, 1))
        self.assertEqual(rec["mismatches"], 1)
        self.assertEqual(rec["mismatch_tokens"], ["0"])
        self.assertEqual(rec, json.loads((self.folder / "record.json").read_text()))
        for f, expected in [("gated_vs_k0", [60, -60, 30]), ("ungated_vs_k0", [30, -45, 30]),
                            ("gated_minus_ungated", [30, -15, 0])]:
            rows = csv_rows(self.folder / (f + ".csv"))
            self.assertEqual([float(r["delta"]) for r in rows], expected)
        row = report[self.key]
        self.assertEqual(row["n"], 2)
        self.assertEqual(row["mismatch_seeds"], [520])
        self.assertEqual(row["gated_delta_mean"], 3)
        self.assertAlmostEqual(row["gated_delta_std"], 98**.5)
        self.assertEqual((row["gated_delta_min"], row["gated_delta_max"]), (-4, 10))
        self.assertEqual(row["gated_delta_wins"], 1)
        self.assertEqual(row["gated_delta_win_rate"], .5)
        self.assertEqual(row["ungated_delta_wins"], 2)
        self.assertEqual(row["gated_minus_ungated_mean"], -2.5)
        self.assertEqual(row["paper_k0_reference"], 91.02)
        self.assertEqual(report, json.loads((self.root / "summary.json").read_text()))
        self.assertEqual(len(csv_rows(self.root / "per_seed.csv")), 2)

    def test_staged_results_no_unpaired_subtraction(self):
        self.assertEqual(results.summarize(self.root, []), {})
        self.assertEqual(csv_rows(self.root / "per_seed.csv"), [])
        a = results.make_record(self.root, self.key, 520, arms([60], [60]))
        b = results.make_record(self.root, self.key, 1520, arms([90], [80]))
        self.assertEqual({p.name for p in self.folder.glob("*.csv")}, {"gated_vs_k0.csv"})
        report = results.summarize(self.root, [a, b])
        with redirect_stdout(io.StringIO()) as stream:
            results.display(report)
        self.assertIn("--", stream.getvalue())
        row = report[self.key]
        self.assertEqual((row["n"], row["n_ungated"]), (2, 0))
        self.assertEqual((row["gated_delta_ties"], row["gated_delta_losses"]), (1, 1))
        self.assertIsNone(row["ungated_delta_mean"])
        self.assertIsNone(row["ungated_delta_win_rate"])
        self.assertEqual(csv_rows(self.root / "summary.csv")[0]["ungated_mean"], "")
        a = results.make_record(self.root, self.key, 520, arms([60], [60], [67]))
        report = results.summarize(self.root, [a, b])
        row = report[self.key]
        self.assertEqual(row["n_ungated"], 1)
        self.assertEqual(row["ungated_seeds"], [520])
        self.assertEqual((row["k0_mean"], row["k0_for_ungated_mean"]), (75, 60))
        self.assertEqual(row["ungated_delta_mean"], 7)
        self.assertEqual(row["gated_minus_ungated_mean"], -7)
        self.assertIsNone(row["ungated_delta_std"])
        self.assertEqual(csv_rows(self.root / "per_seed.csv")[1]["ungated_delta"], "")
        self.assertEqual(csv_rows(self.root / "summary.csv")[0]["n_ungated"], "1")

    def test_malformed_inputs_rejected(self):
        trial = arms([1], [2], [3])
        for bad in ({"gated": trial["gated"]}, {"k0": trial["k0"]}, arms([1], [2], mode="R")):
            with self.assertRaises(ValueError):
                results.make_record(self.root, self.key, 520, bad)
        trial["ungated"][2].clear()
        with self.assertRaises(ValueError):
            results.make_record(self.root, self.key, 520, trial)
        trial = arms([1], [2], [3])
        trial["ungated"][1]["pairs"][0][0] = "bad"
        with self.assertRaises(ValueError):
            results.make_record(self.root, self.key, 520, trial)
        self.assertEqual(list(self.folder.iterdir()), [])
        a = results.make_record(self.root, self.key, 520, arms([40], [50]))
        for b in (a, dict(a, seed=10, count=2), dict(a, seed=10, gated_delta=5),
                  dict(a, seed=10, ungated_delta=0), dict(a, seed=10, k0=float("nan"))):
            with self.assertRaises(ValueError):
                results.summarize(self.root, [a, b])

    def test_interrupted_summary(self):
        a = results.make_record(self.root, self.key, 520, arms([40], [50]))
        results.summarize(self.root, [a])
        old = (self.root / "summary.json").read_bytes()
        with patch.object(results.json, "dump", side_effect=OSError), self.assertRaises(OSError):
            results.summarize(self.root, [a])
        self.assertEqual((self.root / "summary.json").read_bytes(), old)
        self.assertEqual({p.name for p in self.root.iterdir()},
                         {"summary.csv", "summary.json", "per_seed.csv", "pairs"})


if __name__ == "__main__":
    unittest.main()
