"""Statistics and partial-progress checks for paired inference runs."""
import csv
import math
import tempfile
import unittest
from pathlib import Path

from scripts.multiseed_1212.report import COUNTS, write_report


class PairedReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.cells = ["dp_hard_R", "flow_val_R", "flow_random_NR"]
        self.seeds = [20260920, 20260921]

    def pair(self, cell, seed, k0, score, task="a"):
        key = self.cells[cell]
        return dict(task=task, key=key, seed=self.seeds[seed], n=COUNTS[key], k0_score=k0,
                    score=score, k0="/baseline", run="/refined", delta=999)

    def read(self, name):
        with (self.out / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def report(self, rows, tasks=("a",)):
        write_report(self.out, rows, tasks, self.seeds, self.cells)
        return {(r["task"], r["key"]): r for r in self.read("stats.csv")}

    def test_paired_sd_and_equal_cell_macro(self):
        rows = [self.pair(0, 0, 70, 73), self.pair(0, 1, 90, 89),
                self.pair(1, 0, 50, 49), self.pair(1, 1, 30, 33),
                self.pair(2, 0, 40, 40), self.pair(2, 1, 20, 24)]
        result = self.report(rows[::-1])
        hard = result["a", "dp_hard_R"]
        self.assertEqual(float(hard["k0_mean"]), 80)
        self.assertEqual(float(hard["k20_mean"]), 81)
        self.assertAlmostEqual(float(hard["delta_sd"]), math.sqrt(8))
        self.assertEqual(hard["positive"], "1")
        self.assertEqual(float(result["a", "R"]["delta_sd"]), 0)
        self.assertAlmostEqual(float(result["a", "overall"]["delta_mean"]), 4 / 3)
        self.assertAlmostEqual(float(result["a", "overall"]["delta_sd"]), math.sqrt(8 / 9))
        self.assertEqual(result["a", "NR"]["positive"], "1")
        self.assertEqual(self.read("pairs.csv")[0]["delta"], "3")
        self.assertIn("已完成", (self.out / "SUMMARY.md").read_text(encoding="utf-8"))

    def test_missing_pairs_and_independent_tasks(self):
        rows = [self.pair(0, 0, 56, 56), self.pair(1, 1, 70, 72), self.pair(2, 1, 68, 66),
                self.pair(1, 0, 56, 60, "b")]
        result = self.report(rows, ["a", "b"])
        self.assertEqual(result["a", "overall"]["seed_count"], "0")
        self.assertEqual(result["a", "R"]["delta_mean"], "")
        self.assertEqual(result["a", "NR"]["delta_sd"], "")
        self.assertEqual(result["b", "flow_val_R"]["delta_mean"], "4")
        result = self.report(rows + [self.pair(0, 1, 40, 46)], ["a", "b"])
        self.assertEqual(result["a", "overall"]["seeds"], str(self.seeds[1]))
        self.assertEqual(result["a", "overall"]["complete"], "False")
        self.assertEqual(float(result["a", "overall"]["delta_mean"]), 2)
        self.assertIn("未完成", (self.out / "SUMMARY.md").read_text(encoding="utf-8"))
        self.assertEqual(len(self.read("pairs.csv")), 5)
        self.report([])
        self.assertEqual(self.read("pairs.csv"), [])

    def test_invalid_data_never_replaces_valid_results(self):
        row = self.pair(0, 0, 70, 71)
        self.report([row])
        cases = [[row, row]] + [[dict(row, **diff)] for diff in (
            dict(score=float("nan")), dict(k0_score=float("inf")), dict(k0_score=101),
            dict(n=261), dict(task="b"), dict(key="dp_val_R"), dict(seed=20260925),
            dict(k0="relative"), dict(run=""),
        )]
        for invalid in cases:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.report(invalid)
        self.assertEqual(len(self.read("pairs.csv")), 1)

    def test_full_matrix_outputs_60_pairs_and_three_macros(self):
        seeds = list(range(20260920, 20260925))
        rows = [dict(self.pair(0, 0, 65, 66), key=key, n=n, seed=seed)
                for key, n in COUNTS.items() for seed in seeds]
        write_report(self.out, rows, ["a"], seeds, list(COUNTS))
        self.assertEqual(len(self.read("pairs.csv")), 60)
        stats = self.read("stats.csv")
        self.assertEqual(len(stats), 15)
        self.assertEqual([r["cells"] for r in stats[:3]], ["12", "6", "6"])
        self.assertTrue(all(r["positive"] == "5" and r["complete"] == "True" for r in stats))
