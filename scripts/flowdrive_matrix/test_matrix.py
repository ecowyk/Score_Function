"""End-to-end queue tests with simulated nuPlan I/O, without GPUs or nuPlan."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fd_matrix as m
import fd_metrics as metrics
import fd_jobs
import fd_status
from fd_horizon import check_horizon, matrix_dir


class HorizonTests(unittest.TestCase):
    def test_native_requires_own_training_grid_and_provenance(self):
        cfg = dict(model=dict(future_len=40), output="/new/runs/S10-G-b4096-wsd",
                   training=dict(init_from_checkpoint="/new/runs/S10-G-b4096/score/last.pt"))
        state = dict(native_horizon_steps=40, sample_interval_s=0.1)
        def model(length, width=192):
            return SimpleNamespace(future_len=length, temporal_pos=SimpleNamespace(shape=(1, length, width)))
        branch = model(40)
        check_horizon(cfg, state, branch, True)
        for invalid in ({}, dict(state, native_horizon_steps=80), dict(state, sample_interval_s=0.2)):
            with self.assertRaises(ValueError):
                check_horizon(cfg, invalid, branch, True)
        for bad in (model(80), model(40, 128)):
            with self.assertRaises(ValueError):
                check_horizon(cfg, state, bad, True)
        with self.assertRaises(ValueError):
            check_horizon(cfg, state, branch, False)
        old = dict(cfg, model=dict(future_len=80))
        check_horizon(old, {}, model(80), False)
        with self.assertRaises(ValueError):
            check_horizon(old, state, model(80), True)
        cfg["training"]["init_from_checkpoint"] = "/old/runs/S10-G-b4096/score/last.pt"
        with self.assertRaises(ValueError):
            check_horizon(cfg, state, branch, True)

    def test_weights_default_and_override(self):
        for flags, expected in (([], m.SCORE), (["--native-4s"], m.SCORE_4S),
                                (["--native-4s", "--score-dir", "/override"], "/override")):
            with patch.object(sys, "argv", ["fd_matrix.py", "--root", "/test", "--gpus", "0", *flags]):
                args = m.arguments()
                self.assertEqual(args.score_dir, Path("/test") / expected)
                self.assertEqual(args.native_4s, bool(flags))


class MatrixTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.exp = Path(work.name).resolve()
        self.parent = self.exp / "flowdrive_matrix"
        self.assets = dict(checkpoint="file.pth", checkpoint_sha256="c"*64,
                           config="cfg", weights="weights", versions={}, hashes=["a"*64, "b"*64])
        self.args = SimpleNamespace(gpus="0,1,2,3,4,5,6,7", per_gpu=8, cpu_limit=120,
                                    manifest=None, resume=None, hard_root=None, check_only=False)
        tokens = ["a"*16, "b"*16]
        self.cohort = dict(pairs=[["mylog", t] for t in tokens], data_root="",
                           filter=dict(scenario_tokens=tokens, log_names=["mylog"]), reference="dp")
        self.calls, self.fail = [], None
        for mock in (
            patch.object(m, "load_cohorts", return_value=dict.fromkeys(m.CELLS, self.cohort)),
            patch.object(m, "assets_for", return_value=self.assets),
            patch.object(m, "cpu_cap", return_value=128),
            patch.object(m, "database", return_value=self.exp),
            patch.object(m.raw, "ensure_checkpoint", return_value=self.assets["checkpoint_sha256"]),
            patch.object(m, "make_job", side_effect=self.build),
            patch.object(m, "run_process", side_effect=self.simulate),
            patch.object(metrics, "_rows", side_effect=m.read),
            patch.dict(sys.modules, yaml=SimpleNamespace(safe_load=json.loads)),
        ):
            mock.start()
            self.addCleanup(mock.stop)
        for mode in ("NR", "R"):
            old = self.exp / "flowdrive_k0" / mode / "full" / m.CHALLENGE[mode] / "test14-hard"
            key = "hard_" + mode
            job = self.build(None, None, old, key, self.cohort, 0, self.assets, {})
            meta = m.protocol(key, self.cohort, self.assets, 0, False)
            self.simulate(None, job, old, "", meta)
            row, _ = m.validate(old, job, key, self.cohort, self.assets, 0)
            m.write(old / "result.json", m.compact(row))
        self.calls.clear()

    def build(self, entry, db, out, key, cohort, k, assets, budget, smoke=False):
        return dict(dict.fromkeys(fd_jobs.SIM_KEYS, {}), job_name=m.CHALLENGE[key.split("_")[1]],
                    run_metric=True, seed=m.raw.SEED, scenario_filter=cohort["filter"],
                    scenario_builder={}, metric_aggregator={}, planner=fd_jobs.planner(out, assets, k))

    def simulate(self, entry, job, out, ids, meta):
        for sub in ("audit", "launch", "aggregator_metric"):
            (out/sub).mkdir(parents=True)
        k20 = meta["planner"] == "flow_drive_score"
        self.calls.append((meta["stage"], meta["split"], meta["mode"], k20))
        m.write(out/"launch/config.yaml", job)
        m.write(out/"protocol.json", meta)
        if self.fail == self.calls[-1]:
            raise RuntimeError("simulated Ray failure")
        if k20 and meta["stage"]=="smoke":
            m.write(out / "conv_check.json", dict(baseline_ms=1, fast_ms=0.1, max_xy_m=0, max_yaw_rad=0,
                    repeat_xy_m=0, repeat_yaw_rad=0, restored=True, steps=20, fast_backend=["Cudnn"]))
        runner, agg = [], []
        common = dict(planner_name=meta["planner"], aggregator_type="weighted_average")
        threshold = job["planner"]["flow_drive"].get("min_speed_mps")
        value = (.74 if threshold == 0 else .76) if k20 else .75
        for token in meta["tokens"]:
            row = dict(token=token, seed=520, steps=8, states=41, poses=40, post_mode=0,
                       checkpoint_blob=m.raw.BLOB, xy_yaw_sha256="d"*64)
            if k20:
                if job["planner"]["flow_drive"].get("native_4s"):
                    row["score_grid"] = "native40"
                row.update(score_conv=m.METHOD["score_conv"], score_hashes=meta["score_hashes"], score_steps=20, gated=False, frames=100,
                           skipped=20, speed_mps=2.1, final_sha256="e"*64)
                if threshold is not None:
                    row.update(min_speed_mps=threshold, skipped=20 if threshold else 0)
            m.write(out/"audit"/(token+".json"), row)
            runner.append(dict(planner_name=meta["planner"], scenario_name=token,
                               log_name="mylog", succeeded=True))
            agg.append(dict(common, scenario=token, log_name="mylog", score=value,
                            **dict.fromkeys(metrics.METRICS.values(), .9)))
        agg.append(dict(common, scenario="final_score", log_name=None, score=value, num_scenarios=len(runner)))
        m.write(out/"runner_report.parquet", runner)
        m.write(out/"aggregator_metric"/(job["job_name"]+".parquet"), agg)

    def execute(self):
        with contextlib.redirect_stdout(io.StringIO()):
            m.run_matrix(self.args, None, self.exp, self.exp, self.parent)

    def test_six_pairs_ten_new_and_no_overwrite(self):
        old = self.exp/"flowdrive_k0"
        snapshot = {p:p.stat().st_mtime_ns for p in old.rglob("*")}
        self.execute()
        self.assertEqual(snapshot, {p:p.stat().st_mtime_ns for p in old.rglob("*")})
        self.assertEqual(sum(c[0]=="smoke" for c in self.calls), 1)
        full = [c for c in self.calls if c[0]=="full"]
        self.assertEqual((len(full), sum(c[-1] for c in full)), (10, 6))
        root = next(self.parent.iterdir())
        summary = m.read(root/"summary.json")
        self.assertEqual(list(summary), m.CELLS)
        self.assertTrue(all(r["delta"]==1. and r["skip_rate"]==.2 for r in summary.values()))
        self.assertEqual(len(list((root/"pairs").glob("*.csv"))), 6)
        self.calls.clear()
        self.args.resume = Path("latest")
        self.execute()
        self.assertFalse(self.calls)

    def test_resume_partial_no_replay_and_drift_rejection(self):
        self.fail = ("full", "test14-random", "NR", True)
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            self.execute()
        root = next(self.parent.iterdir())
        self.assertEqual(m.read(root/"state.json")["state"], "failed")
        broken = Path(m.read(root/"state.json")["out"])
        self.calls.clear()
        self.args.resume = root
        self.fail = None
        self.execute()
        self.assertEqual(len(self.calls), 7)
        self.assertTrue((broken/"protocol.json").exists())
        self.assertFalse((broken/"result.json").exists())
        self.assets["hashes"][0] = "0"*64
        with self.assertRaisesRegex(ValueError, "Frozen assets"):
            self.execute()

    def test_missing_R_does_not_reuse_NR(self):
        old_r = next(m.hard_candidates(self.exp, "R"))
        (old_r/"result.json").unlink()
        self.execute()
        self.assertIn(("full", "test14-hard", "R", False), self.calls)
        self.assertNotIn(("full", "test14-hard", "NR", False), self.calls)

    def test_preflight_only(self):
        self.args.check_only = True
        self.execute()
        self.assertFalse(self.calls)
        self.assertFalse(self.parent.exists())

    def test_native_latest_status_resume_and_audit_are_isolated(self):
        with patch.dict(os.environ, NUPLAN_EXP_ROOT=str(self.exp)):
            self.execute()
            original = fd_status._latest()
            self.assertIsNone(fd_status._latest(True))
            self.parent = self.exp / matrix_dir(True)
            self.assets["native_4s"] = True
            self.execute()
            root = fd_status._latest(True)
            self.assertEqual(fd_status._latest(), original)
            plan = m.read(root / "plan.json")
            self.assertEqual(plan["inputs"]["score"]["score_grid"], "native40")
            self.args.resume = original
            with self.assertRaisesRegex(ValueError, "Invalid --resume"):
                self.execute()
            self.calls.clear()
            self.args.resume = Path("latest")
            self.execute()
            self.assertFalse(self.calls)
            audit = next((Path(plan["cells"][0]["k20"]) / "audit").glob("*.json"))
            m.write(audit, dict(m.read(audit), score_grid="prefix40"))
            with self.assertRaisesRegex(ValueError, "wrong Score grid"):
                self.execute()


if __name__ == "__main__":
    unittest.main()
