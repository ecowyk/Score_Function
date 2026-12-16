"""Offline fixtures for recovering the DP/Flow K0 nuPlan scene identities."""
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import fd_cohorts as cohorts
else:
    import fd_cohorts as cohorts


def _offline_yaml(path):
    # No PyYAML on the lightweight test host. Keep the real pinned token lists.
    body = path.read_text(encoding="utf-8")
    if path.name == "config.yaml":
        return json.loads(body)
    return dict(_target_="nuplan.planning.scenario_builder.scenario_filter.ScenarioFilter",
                scenario_types=list(range(14)), timestamp_threshold_s=15, shuffle=False,
                remove_invalid_goals=True, num_scenarios_per_type=20,
                log_names="${splitter.log_splits.val}",
                scenario_tokens=re.findall(r'^  - "?([a-f0-9]{16})"?$', body, re.M) or None)


class CohortTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.exp = Path(tmp.name).resolve()
        self.manifest = self.exp / "friday_relay_1211/inputs.json"
        self.manifest.parent.mkdir()
        self.records, self.tables = {}, {}
        mock = patch.object(cohorts, "_rows", side_effect=self.tables.__getitem__)
        mock.start()
        self.addCleanup(mock.stop)
        try:
            import yaml  # noqa: F401
        except ImportError:
            mock = patch.object(cohorts, "_yaml", side_effect=_offline_yaml)
            mock.start()
            self.addCleanup(mock.stop)
        self.hard = self.archive("dp_hard_NR")
        self.random = self.archive("dp_random_R")
        self.val = self.archive("dp_val_NR")

    def archive(self, key):
        run = self.exp / key
        self.records[key] = {"k0": str(run)}
        split = key.split("_")[1]
        tokens = cohorts._filter(split)["scenario_tokens"] or [f"{i:016x}" for i in range(261)]
        report = run / "runner_report.parquet"
        agg = run / "aggregator_metric/scores.parquet"
        agg.parent.mkdir(parents=True)
        report.touch()
        agg.touch()
        rows = [dict(scenario_name=t, log_name=f"log_{i // 2}", succeeded=True)
                for i, t in enumerate(tokens)]
        details = [dict(scenario=r["scenario_name"], log_name=r["log_name"]) for r in rows]
        summary = dict(scenario="turn", log_name=None)
        final = dict(scenario="final_score", log_name=None, num_scenarios=len(rows))
        self.tables[report] = rows[::-1]
        self.tables[agg] = details + [summary, final]
        return run, rows, details, final

    def load(self):
        self.manifest.write_text(json.dumps(self.records))
        return cohorts.load_cohorts(self.exp)

    def test_frozen_pairs(self):
        cfg = self.val[0] / "code/hydra/config.yaml"
        cfg.parent.mkdir(parents=True)
        cfg.write_text(json.dumps({"scenario_builder": {"data_root": str(self.exp)}}))
        jobs = self.load()
        self.assertEqual(len(jobs), 6)
        for split, n in (("hard", 272), ("random", 261), ("val", 1118)):
            nr, r = jobs[split + "_NR"], jobs[split + "_R"]
            self.assertEqual(nr, r)
            self.assertIsNot(nr["filter"], r["filter"])
            self.assertEqual(len(nr["pairs"]), n)
            filt = nr["filter"]
            self.assertEqual(filt["scenario_tokens"], sorted(t for _, t in nr["pairs"]))
            self.assertEqual(filt["log_names"], sorted({log for log, _ in nr["pairs"]}))
            self.assertIsNone(filt["num_scenarios_per_type"])
            self.assertIsNone(filt["limit_total_scenarios"])
            self.assertNotIn("${", json.dumps(filt))
        self.assertEqual(jobs["val_NR"]["data_root"], str(self.exp))
        self.assertEqual(jobs["random_NR"]["reference"], str(self.random[0]))
        self.assertEqual(jobs["hard_R"]["data_root"], "")

    def test_missing_archives_and_priority(self):
        flow = self.archive("flow_random_R")[0]
        self.assertEqual(self.load()["random_R"]["reference"], str(self.random[0]))
        (self.random[0] / "runner_report.parquet").unlink()
        old = self.exp / "b4096_launch_gate_1210/inputs.json"
        old.parent.mkdir()
        old.write_text(json.dumps({"flow_random_R": self.records.pop("flow_random_R")}))
        self.assertEqual(self.load()["random_NR"]["reference"], str(flow))
        with self.assertRaisesRegex(FileNotFoundError, "test14-random"):
            cohorts.load_cohorts(self.exp, self.manifest)

    def test_hydra_paths_are_local_and_relocatable(self):
        run = self.val[0]
        cfg = run / "code/hydra/config.yaml"
        cfg.parent.mkdir(parents=True)
        cfg.write_text(json.dumps(dict(runner_report_file="${output_dir}/alternate.parquet",
                                       aggregator_save_path="${output_dir}/alternate",
                                       scenario_builder=dict(data_root="${oc.env:NUPLAN_DATA_ROOT}"))))
        self.assertEqual(self.load()["val_NR"]["data_root"], "")
        for src, dst in [("runner_report.parquet", "alternate.parquet"),
                         ("aggregator_metric/scores.parquet", "alternate/scores.parquet")]:
            (run / dst).parent.mkdir(exist_ok=True)
            (run / src).rename(run / dst)
            self.tables[run / dst] = self.tables.pop(run / src)
        self.assertEqual(self.load()["val_R"]["reference"], str(run))
        self.assertIsNone(cohorts._archive_path(run, "${output_dir}/../other"))
        self.assertIsNone(cohorts._archive_path(run, "${stray_variable}/other"))

    def test_reject_corrupt_rows(self):
        _, runner, agg, final = self.random
        for row, key, val in (
            (runner[0], "succeeded", False),
            (runner[0], "scenario_name", ""),
            (runner[0], "scenario_name", runner[1]["scenario_name"]),
            (runner[0], "log_name", None),
            (agg[0], "scenario", agg[1]["scenario"]),
            (agg[1], "log_name", "different"),
            (final, "num_scenarios", 260),
        ):
            with self.subTest(key=key, val=val), patch.dict(row, {key: val}):
                with self.assertRaises(ValueError):
                    self.load()

    def test_wrong_val_must_not_fall_back(self):
        self.archive("flow_val_NR")
        self.val[1][0]["scenario_name"] = self.val[2][0]["scenario"] = "a" * 16
        with self.assertRaisesRegex(ValueError, "val14 K0 differs"):
            self.load()

    def test_split_digest(self):
        tokens = cohorts._filter("hard")["scenario_tokens"]
        bad = dict(cohorts._filter("hard"), scenario_tokens=tokens[1:] + ["b" * 16])
        with patch.object(cohorts, "_yaml", return_value=bad), self.assertRaisesRegex(ValueError, "SHA-256"):
            self.load()

    def test_different_mode_pairs(self):
        _, runner, agg, _ = self.archive("dp_random_NR")
        runner[0]["log_name"] = agg[0]["log_name"] = "another_log"
        with self.assertRaisesRegex(ValueError, "NR/R"):
            self.load()


if __name__ == "__main__":
    unittest.main()
