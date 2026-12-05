"""Pure-Python unit tests for scripts/analyze_reactive_failures.py."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_reactive_failures as mod


def make_row(
    scenario: str,
    score: float,
    *,
    log_name: str = "log_a",
    scenario_type: str = "changing_lane",
    collision: float = 1.0,
    drivable: float = 1.0,
    direction: float = 1.0,
    making_progress: float = 1.0,
    ttc: float = 1.0,
    route_progress: float = 0.9,
    comfort: float = 1.0,
) -> dict:
    return {
        "log_name": log_name,
        "scenario": scenario,
        "scenario_type": scenario_type,
        "score": score,
        "no_ego_at_fault_collisions": collision,
        "drivable_area_compliance": drivable,
        "driving_direction_compliance": direction,
        "ego_is_making_progress": making_progress,
        "time_to_collision_within_bound": ttc,
        "ego_progress_along_expert_route": route_progress,
        "ego_is_comfortable": comfort,
    }


class AnalyzeReactiveFailuresTests(unittest.TestCase):
    def test_paired_diagnosis_identifies_new_zero_gates_and_contributions(self):
        base = [
            make_row("tok_zero_col", 0.95, scenario_type="changing_lane", collision=1.0),
            make_row("tok_zero_drv", 0.75, scenario_type="turning", drivable=1.0),
            make_row("tok_rescued", 0.00, scenario_type="changing_lane", collision=0.0),
            make_row("tok_tie", 0.80, scenario_type="following"),
        ]
        refined = [
            make_row("tok_zero_col", 0.00, scenario_type="changing_lane", collision=0.0, ttc=0.0),
            make_row("tok_zero_drv", 0.00, scenario_type="turning", drivable=0.0),
            make_row("tok_rescued", 0.90, scenario_type="changing_lane", collision=1.0),
            make_row("tok_tie", 0.80, scenario_type="following"),
        ]
        res = mod.analyze_paired_records(
            base,
            refined,
            label="DP_hard_R_test",
            base_final_score_100=62.5,
            refined_final_score_100=42.5,
        )
        self.assertEqual(res["num_scenarios"], 4)
        self.assertAlmostEqual(res["scenario_mean_delta"], -20.0, places=6)
        self.assertEqual(res["counts"], {"improved": 1, "degraded": 2, "tied": 1})

        decomp = res["mean_contribution_decomposition"]
        self.assertAlmostEqual(decomp["positive_contribution"], 90.0 / 4.0, places=6)
        self.assertAlmostEqual(decomp["negative_contribution"], (-95.0 - 75.0) / 4.0, places=6)
        self.assertAlmostEqual(decomp["net_delta"], -20.0, places=6)
        self.assertEqual(decomp["new_zero_count"], 2)
        self.assertEqual(decomp["rescued_zero_count"], 1)

        self.assertEqual(
            res["new_zero_gate_counts"],
            {"no_ego_at_fault_collisions": 1, "drivable_area_compliance": 1},
        )
        self.assertEqual(res["rescued_zero_gate_counts"], {"no_ego_at_fault_collisions": 1})

        # Worst degraded case comes first
        self.assertEqual(res["top_degraded"][0]["scenario"], "tok_zero_col")
        self.assertIn("no_ego_at_fault_collisions(NEW:1.00->0)", res["top_degraded"][0]["gates_hit"])
        self.assertEqual(res["top_improved"][0]["scenario"], "tok_rescued")

        # Markdown and output writers work end-to-end
        md = mod.render_markdown_report(res)
        self.assertIn("DP_hard_R_test", md)
        self.assertIn("tok_zero_col", md)
        self.assertIn("no_ego_at_fault_collisions", md)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            mod.write_pair_outputs(res, out_dir)
            self.assertTrue((out_dir / "DP_hard_R_test_report.md").is_file())
            summary = json.loads((out_dir / "DP_hard_R_test_summary.json").read_text())
            self.assertEqual(summary["num_scenarios"], 4)
            with (out_dir / "DP_hard_R_test_paired.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)

    def test_mismatched_or_duplicate_scenarios_raise(self):
        base = [make_row("a", 0.5), make_row("b", 0.6)]
        refined = [make_row("a", 0.5), make_row("c", 0.6)]
        with self.assertRaises(ValueError):
            mod.analyze_paired_records(base, refined)

        dup = [make_row("a", 0.5), make_row("a", 0.6)]
        with self.assertRaises(ValueError):
            mod.analyze_paired_records(dup, base)

    def test_parse_pair_spec(self):
        label, k0, k20 = mod.parse_pair_spec("DP_R::/tmp/k0::/tmp/k20")
        self.assertEqual(label, "DP_R")
        self.assertEqual(k0, Path("/tmp/k0"))
        self.assertEqual(k20, Path("/tmp/k20"))
        with self.assertRaises(ValueError):
            mod.parse_pair_spec("invalid_spec")


if __name__ == "__main__":
    unittest.main()
