"""Offline integration test. Simulate only the external job and parquet reader."""
import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import r1_metrics as metrics
import r1_run as run
from test_protocol import audit, tokens


class QueueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.args = SimpleNamespace(resume=None, gpus="0,1")
        self.signature = {"assets": {"ckpt_sha": run.SHA256}}
        self.calls = []
        self.tables = {}
        self.tokens = tokens()
        self.interrupt = self.diff = False
        self.output = io.StringIO()
        for ctx in (redirect_stdout(self.output), redirect_stderr(self.output),
                    patch.object(metrics, "_rows", side_effect=self.tables.__getitem__),
                    patch.object(run, "build_job", return_value={}),
                    patch.object(run, "run_process", side_effect=self.simulate)):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def simulate(self, entry, job, out, gpus, meta):
        self.calls.append(meta["label"])
        k = meta["k"]
        smoke = meta["label"].startswith("smoke")
        self.assertEqual(gpus, "0" if smoke else "0,1")
        ids = self.tokens[:1] if smoke else self.tokens
        (out / "audit").mkdir(parents=True)
        run.write(out / "protocol.json", meta)
        if self.interrupt and k and not smoke:
            raise RuntimeError("simulated failure")
        # nuPlan filters the *input* parquet paths by challenge before writing
        # any aggregate. An unqualified stage can exit 0 with an empty folder.
        metric = out / "metrics" / "ego_progress.parquet"
        metric.parent.mkdir()
        metric.touch()
        if not any(run.CHALLENGE in str(p) for p in metric.parent.rglob("*.parquet")):
            return
        aggregated = out / "aggregator_metric" / (run.CHALLENGE + "_metrics.parquet")
        aggregated.parent.mkdir()
        aggregated.touch()
        runners, results = [], []
        self.tables[out / "runner_report.parquet"] = runners
        self.tables[aggregated] = results
        planner = metrics.PLANNERS[int(k > 0)]
        score = 0.76 if k else 0.75
        common = dict(planner_name=planner, aggregator_type="weighted_average", score=score)
        for t in ids:
            row = audit(t, k, checkpoint=run.SHA256)
            if k and self.diff:
                row["native"]["poses"][1][0] += 1
            run.write(out / "audit" / f"{t}.json", row)
            runners.append(dict(planner_name=planner, succeeded=True, scenario_name=t, log_name="L"))
            results.append(dict(common, scenario=t, log_name="L", **dict.fromkeys(metrics.METRICS.values(), 0.8)))
        results.append(dict(common, scenario="final_score", log_name=None, num_scenarios=len(ids)))

    def queue(self):
        run.run_queue(self.args, None, None, self.base, self.signature,
                      {"scenario_tokens": self.tokens}, {})

    def test_metric_discovery_for_every_stage(self):
        self.queue()
        root = run.locate(self.base, "latest")
        done = run.read(root / "state.json")["done"]
        self.assertEqual(set(done), {"smoke_K0", "smoke_K20", "hard_NR_K0", "hard_NR_K20"})
        for record in done.values():
            self.assertIn("closed_loop_nonreactive_agents", record["path"])
            self.assertEqual((root / record["path"]).parent, root)

    def test_interrupted_k20_then_resume(self):
        self.interrupt = True
        with self.assertRaisesRegex(RuntimeError, "simulated failure"):
            self.queue()
        root = run.locate(self.base, "latest")
        self.assertEqual(run.status(root), "failed")
        self.assertFalse((root / "summary.json").exists())
        self.args.resume = "latest"
        self.interrupt = False
        self.queue()
        self.assertEqual(self.calls, ["smoke_K0", "smoke_K20", "hard_NR_K0", "hard_NR_K20", "hard_NR_K20"])
        self.assertEqual(run.status(root), "complete")
        summary = run.read(root / "summary.json")
        self.assertEqual((summary["delta"], summary["matched_scenarios"]), (1.0, 272))
        with (root / "paired.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 272)
        self.queue()
        self.assertEqual(len(self.calls), 5)
        self.signature["assets"]["ckpt_sha"] = "different"
        with self.assertRaisesRegex(ValueError, "protocol differs"):
            self.queue()

    def test_reject_smoke_mismatch_before_full_sim(self):
        self.diff = True
        with self.assertRaisesRegex(ValueError, "first-frame proposals differ"):
            self.queue()
        self.assertEqual(self.calls, ["smoke_K0", "smoke_K20"])
        root = run.locate(self.base, "latest")
        self.assertEqual(run.status(root), "failed")
        self.assertFalse((root / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
