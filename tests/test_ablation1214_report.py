"""CPU-only nuPlan-shaped parquet fixtures. No live queue files are accessed."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.ablation_1214 import report


def fixture(root, scores):
    # First two rows share a token. Their log names disambiguate them.
    ids = [("a", "x"), ("b", "x"), ("b", "y")]
    agg = root / "aggregator_metric"
    agg.mkdir(parents=True)
    (root / "code/hydra").mkdir(parents=True)
    (root / "code/hydra/config.yaml").write_text("aggregator_save_path: " + str(agg))
    pd.DataFrame([dict(log_name=log, scenario_name=s, succeeded=True) for log, s in ids]
                 ).to_parquet(root / "runner_report.parquet")
    records = [dict(log_name=log, scenario=s, score=v,
                    **{c: v / (i + 1) for i, c in enumerate(report.METRICS.values())})
               for (log, s), v in zip(ids, scores)]
    records += [dict(log_name=None, scenario="group_a", score=0.0, num_scenarios=1),
                dict(log_name=None, scenario="final_score", score=sum(scores)/3, num_scenarios=3)]
    pd.DataFrame(records).to_parquet(agg / "official.parquet")


class AblationReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.base, self.ref = self.out / "base", self.out / "ref"
        fixture(self.base, [.0, .3, .9])
        fixture(self.ref, [.6, .0, .9])
        self.path = self.ref / "aggregator_metric/official.parquet"

    def compare(self):
        return report.metrics(self.base, self.ref, 3)

    def test_pairs_six_metrics_and_excludes_smoke_and_unrelated_attempts(self):
        frame = pd.read_parquet(self.path)
        frame.iloc[::-1].to_parquet(self.path)
        (self.path.parent / "SMOKE.parquet").touch()
        (self.ref / "old_attempt/aggregator_metric").mkdir(parents=True)
        (self.ref / "old_attempt/aggregator_metric/stale.parquet").touch()
        stats = self.compare()
        self.assertEqual((stats["new_zeros"], stats["rescued"]), (1, 1))
        self.assertAlmostEqual(stats["score"], 50.0)
        self.assertAlmostEqual(stats["delta"], 10.0)
        for i, k in enumerate(("NC", "DAC", "Prog", "TTC", "Comfort", "Route")):
            self.assertAlmostEqual(stats["submetric_deltas"][k], 10.0 / (i + 1))

    def test_smoke_only_ambiguous_or_escaping_aggregate_rejected(self):
        another = self.path.parent / "another.parquet"
        another.touch()
        with self.assertRaises(ValueError):
            self.compare()
        another.unlink()
        self.path.rename(self.path.parent / "suffix_smoke.parquet")
        with self.assertRaises(ValueError):
            self.compare()
        self.path.symlink_to(self.base / "aggregator_metric/official.parquet")
        with self.assertRaises(ValueError):
            self.compare()
        with self.assertRaises(ValueError):
            report.official_parquet(self.ref, self.base / "aggregator_metric")

    def test_failed_misaligned_or_nonfinite_results_rejected(self):
        original = pd.read_parquet(self.path)
        for i, name, value in [(1, "scenario", "wrong"), (1, "log_name", "a"),
                               (1, report.METRICS["Route"], float("nan")),
                               (4, "num_scenarios", 2), (4, "score", 1.2)]:
            with self.subTest(i=i, column=name), self.assertRaises(ValueError):
                frame = original.copy()
                frame.loc[i, name] = value
                frame.to_parquet(self.path)
                self.compare()
        original.to_parquet(self.path)
        runner = self.ref / "runner_report.parquet"
        frame = pd.read_parquet(runner)
        frame.loc[0, "succeeded"] = False
        frame.to_parquet(runner)
        with self.assertRaises(ValueError):
            self.compare()
        frame.loc[0, "succeeded"] = True
        frame.loc[0, "log_name"] = "other"
        frame.to_parquet(runner)
        original.loc[0, "log_name"] = "other"
        original.to_parquet(self.path)
        with self.assertRaisesRegex(ValueError, "between"):
            self.compare()

    def row(self, variant, vmin, scope="all_frames"):
        run = self.base if variant == "k0" else self.ref
        frames = 3 if scope == "first_frame" else 10
        skipped = 1 if vmin else 0
        audit = dict(scope=scope, frames=frames, skipped=skipped, skip_rate=skipped/frames,
                     ego_xy_m=.12345, neighbor_xy_m=.75 if variant == "dp_native_joint" else None)
        return dict(key="dp_hard_NR", variant=variant, vmin=vmin, n=3, run=str(run),
                    metrics=report.metrics(self.base, run, 3), audit=audit)

    def test_sweep_republishes_after_each_result_and_preserves_audit_scope(self):
        rows = [self.row("k0", None, "disabled"), self.row("ours", 1.5, "first_frame"),
                self.row("ours", 0.0)]
        report.write_report(self.out, "sweep", rows, [0., 3.])
        first = (self.out / "SUMMARY.md").read_text()
        for expected in ("待测", "各场景首帧 1/3 (33.33%)", "全帧 0/10 (0.00%)",
                         "Δ vs 1.5", "ΔComfort", "ΔRoute", "新增归零", "救回"):
            self.assertIn(expected, first)
        rows.append(self.row("ours", 3.))
        rows[-1]["metrics"].update(score=48., delta=8.)
        report.write_report(self.out, "sweep", rows, [0., 3.])
        final = (self.out / "SUMMARY.md").read_text()
        self.assertNotIn("| 待测 |", final)
        self.assertIn("48.0000 | +8.0000 | -2.0000", final)
        result = json.loads((self.out / "SUMMARY.json").read_text())
        self.assertEqual(result["rows"][-1]["delta_vs_1_5"], -2.)
        self.assertEqual(result["rows"][-1]["audit"]["skip_rate"], .1)
        rows[-1]["audit"]["skip_rate"] = .5
        with self.assertRaises(ValueError):
            report.write_report(self.out, "sweep", rows, [0., 3.])
        self.assertEqual((self.out / "SUMMARY.md").read_text(), final)

    def test_native_has_four_rows_per_threshold_and_marks_missing_diagnostics(self):
        rows = [self.row("k0", None)] + [self.row(a, 1.5) for a in report.VARIANTS]
        report.write_report(self.out, "native", rows, [1.5, 0.0])
        text = (self.out / "SUMMARY.md").read_text()
        for name in ("DP K0", "Ours B4096-WSD", "dp_native_frozen_nbr", "dp_native_joint"):
            self.assertEqual(text.count("| " + name + " |"), 2)
        self.assertIn("0.1235 | 0.7500", text)
        self.assertIn("0.1235 | —", text)
        self.assertIn("不能归因", text)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            report.write_report(self.out, "native", rows + [rows[0]], [1.5])
