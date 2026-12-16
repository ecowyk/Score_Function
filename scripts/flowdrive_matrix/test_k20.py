"""Exercise the combined launcher, not just the summary, with simulated nuPlan outputs."""
import contextlib
import csv
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fd_k20 as k
import fd_matrix as m
import test_matrix


class PipelineTest(unittest.TestCase):
    def setUp(self):
        fixture = self.fx = test_matrix.MatrixTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.out = fixture.exp / "native_train"
        self.grid = self.out / k.SUBDIR
        with patch.object(sys, "argv", ["fd_k20", "--experiment", str(self.out), "--gpus", "0,1,2,3,4,5,6,7"]):
            self.args = k.arguments()
        self.training = []
        self.events = []
        fixture.assets.update(native_4s=True)
        for item in (
            patch.object(m.raw, "configure", return_value=(None, fixture.exp, fixture.exp)),
            patch.object(m, "active_pids", return_value=[]),
            patch.object(m, "checkpoint_for", return_value=(Path("file.pth"), "c"*64)),
            patch.object(k.subprocess, "run", side_effect=self.train),
            patch.object(m, "run_process", side_effect=self.sim),
        ):
            item.start()
            self.addCleanup(item.stop)

    def train(self, cmd, check, env):
        self.training.append(cmd)
        self.assertTrue(check)
        self.assertIn("launch.py", cmd[2])
        self.assertFalse(self.events)
        if "--check-only" in cmd:
            return
        for name, (epochs, steps) in k.train.BUDGETS.items():
            path = self.out / "runs" / name / "score"
            path.mkdir(parents=True, exist_ok=True)
            m.write(path / "status.json", dict(state="complete", epoch=epochs, step=steps))
        ema = self.args.score_dir / "final_ema.pt"
        ema.write_bytes(b"4s weights")
        self.fx.assets["hashes"][1] = m.sha(ema)
        m.write(self.out / "queue.json", dict(state="complete", stage=k.train.WSD,
                host="node", ema=str(ema), sha256=m.sha(ema)))

    def sim(self, entry, job, out, ids, meta):
        self.assertTrue(k.handoff(self.args))
        self.assertEqual(meta["planner"], "flow_drive_score")
        self.assertEqual(meta["refinement"]["steps"], 20)
        self.assertEqual(meta["refinement"]["score_grid"], "native40")
        self.events.append((meta["refinement"]["min_speed_mps"], meta["stage"], meta["split"], meta["mode"]))
        self.fx.simulate(entry, job, out, ids, meta)

    def run_pipeline(self):
        with contextlib.redirect_stdout(io.StringIO()):
            k.pipeline(self.args)

    def test_one_command_order_official_refs_paired_contrast_and_replay(self):
        self.run_pipeline()
        self.assertEqual(len(self.training), 1)
        self.assertNotIn("--resume", self.training[0])
        expected = []
        for threshold in (1.5, 0.0):
            expected.append((threshold, "smoke", "test14-hard", "NR"))
            expected.extend((threshold, "full", split, mode) for split in
                            ("test14-hard", "test14-random", "val14") for mode in ("NR", "R"))
        self.assertEqual(self.events, expected)
        with (self.grid / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["key"] for r in rows], m.CELLS)
        self.assertEqual([float(r["paper_k0"]) for r in rows], [77.86, 73.09, 91.02, 87.28, 91.21, 85.37])
        for row in rows:
            self.assertEqual(float(row["gated_minus_ungated"]), 2.0)
            self.assertAlmostEqual(float(row["ungated_minus_paper"]), 74 - float(row["paper_k0"]))
            self.assertEqual(float(row["ungated_skip_rate"]), 0)
        self.assertEqual(len(list((self.grid / "pairs").glob("*.csv"))), 6)
        with (self.grid / "pairs/hard_NR.csv").open() as stream:
            pair = next(csv.DictReader(stream))
        self.assertNotIn("k0", pair)
        self.assertEqual(float(pair["delta"]), 2)
        self.assertFalse((self.grid / "ungated/hard_NR/k0").exists())
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertFalse(k.show(self.out))
        self.assertIn("12/12", output.getvalue())
        self.events.clear()
        self.args.resume = True
        self.run_pipeline()
        self.assertEqual(len(self.training), 1)
        self.assertFalse(self.events)

    def test_first_phase_failure_stops_then_resumes_without_gated_replay(self):
        self.fx.fail = ("full", "val14", "R", True)
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            self.run_pipeline()
        self.assertTrue(all(e[0] == 1.5 for e in self.events))
        self.assertEqual(m.read(self.grid / "state.json")["state"], "failed")
        old = Path(m.read(self.grid / "state.json")["out"])
        self.fx.fail = None
        self.events.clear()
        self.args.resume = True
        self.run_pipeline()
        self.assertEqual(len(self.training), 1)
        self.assertEqual(len(self.events), 8)
        self.assertEqual(self.events[0], (1.5, "full", "val14", "R"))
        self.assertTrue(all(e[0] == 0 for e in self.events[1:]))
        self.assertTrue((old / "protocol.json").exists())
        self.assertFalse((old / "result.json").exists())

    def test_changed_ema_or_mismatched_receipt_stops_before_simulation(self):
        k.train_first(self.args, {})
        self.args.resume = True
        q = m.read(self.out / "queue.json")
        m.write(self.out / "queue.json", dict(q, stage=k.train.MAIN))
        with self.assertRaisesRegex(ValueError, "WSD completion"):
            self.run_pipeline()
        m.write(self.out / "queue.json", q)
        (self.args.score_dir / "final_ema.pt").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.run_pipeline()
        self.assertFalse(self.events)
        self.assertEqual(len(self.training), 1)

    def test_training_failure_never_starts_grid(self):
        with patch.object(k.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "train")):
            with self.assertRaises(subprocess.CalledProcessError):
                self.run_pipeline()
        self.assertFalse(self.grid.exists())
        self.assertFalse(self.events)

    def test_resume_training_and_reject_altered_results(self):
        self.out.mkdir()
        m.write(self.out / "queue.json", dict(state="failed"))
        self.args.resume = True
        self.run_pipeline()
        self.assertIn("--resume", self.training[0])
        self.events.clear()
        path = next((self.grid / "ungated/hard_NR/k20").rglob("audit/*.json"))
        m.write(path, dict(m.read(path), skipped=1))
        with self.assertRaisesRegex(ValueError, "invalid K20 audit"):
            self.run_pipeline()
        self.assertFalse(self.events)

    def test_check_only_never_schedules_a_job(self):
        self.args.check_only = True
        with patch.object(m.raw, "preflight") as check:
            self.run_pipeline()
            check.assert_called_once()
        self.assertIn("--check-only", self.training[0])
        self.assertFalse(self.out.exists())
        self.assertFalse(self.events)
