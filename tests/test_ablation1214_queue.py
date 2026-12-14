"""Full controller tests on synthetic Hydra, Parquet and per-frame results."""
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_ablation1214_protocol as fixtures

from scripts.ablation_1214 import run
from scripts.ablation_1214.frames import FrameLog
from scripts.ablation_1214.run import DP, Job, p, relay

ORDER = ("flow_random_NR dp_random_NR dp_hard_R flow_hard_R flow_random_R "
         "flow_hard_NR dp_hard_NR dp_random_R dp_val_NR flow_val_NR dp_val_R flow_val_R").split()
SCHEDULE = dict(t0=.2, alpha_t0=.8, sigma_t0=.08, sigma_tilde=.1)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ProtocolTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.root = self.fixture.root
        self.out = {t: self.root / t for t in ("sweep", "native")}
        prior = self.root / "old/status.json"
        relay.atomic_json(prior, dict(state="complete", pairs=60))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(run, "PREVIOUS", prior))
        self.stack.enter_context(patch.object(run, "ROOTS", self.out))
        self.stack.enter_context(patch.object(run, "simulate", self.simulate))
        self.gpus = self.stack.enter_context(patch.object(run, "check_devices"))
        by_family = {}
        for family in ("dp", "flow"):
            c = self.fixture.cell(family)
            self.fixture.save(c.ref, c.base, 75.)
            self.fixture.save(c.wsd, p.build(c, 1.5, "ours", c.wsd, 8), 76.)
            if c.native:
                self.audits(c.wsd, 1.5)
            by_family[family] = c
        self.cells = {key: p.Cell(key, c.ref, c.base, c.keys, 75., c.native, c.wsd, 76.)
                      for key in ORDER for c in [by_family[key.split("_")[0]]]}
        self.stack.enter_context(patch.object(run.preflight, "prepare",
                                             return_value=(self.cells, p.fingerprints(), SCHEDULE)))
        self.launched = []
        self.fail = self.mismatch = None

    def audits(self, directory, vmin):
        self.fixture.audits(directory, vmin)
        for path in (directory / "refinement_audit").glob("*.json"):
            relay.atomic_json(path, dict(p.read(path), timestamp_us=int(path.stem)))

    def simulate(self, cell, cfg, directory, ids, lock):
        wrapper = p.planner(cfg)
        variant = wrapper.get("variant", "ours")
        vmin = wrapper["min_speed_mps"]
        job = Job(cell.key, variant, None if variant == "k0" else vmin)
        self.launched.append(job)
        if job == self.fail:
            directory.mkdir(parents=True)
            raise RuntimeError("interrupted")
        self.fixture.save(directory, cfg, 75. if variant == "k0" else 77.)
        if cell.native:
            self.audits(directory, vmin)
        for i, speed in enumerate((.8, 3.)):
            logger = FrameLog(directory / "frames")
            for j in range(2):
                inp = SimpleNamespace(
                    history=SimpleNamespace(ego_states=[SimpleNamespace(time_point=SimpleNamespace(time_us=i+j))]),
                    iteration=SimpleNamespace(index=j))
                skip = speed < vmin
                applied = not skip and variant != "k0"
                logger.record(inp, dict(
                    speed_gated=skip, completed_steps=20 if applied else 0, schedule=SCHEDULE,
                    ego_xy_m=.2 if applied else 0., valid_neighbors=1,
                    neighbor_xy_m=.3 if applied and variant == "dp_native_joint" else 0.,
                    mask_sha256="d"*64, sample_sha256=("a" if job == self.mismatch else "c")*64,
                    step1_error=None if skip else 0.))
            logger.finish(2)

    def test_check_only_no_writes_or_gpu(self):
        before = {f: f.stat().st_mtime_ns for f in self.root.rglob("*")}
        run.main(["all", "--check-only"])
        self.assertEqual(before, {f: f.stat().st_mtime_ns for f in self.root.rglob("*")})
        self.gpus.assert_not_called()
        self.assertFalse(self.launched)

    def test_full_order_real_summaries_and_resume(self):
        prior_bytes = run.PREVIOUS.read_bytes()
        run.main(["all"])
        self.assertEqual([Job(k, "ours", v) for v in (0., 3.) for k in ORDER], self.launched[:24])
        self.assertEqual(self.launched[24:], [Job(DP, "k0", None)] + [
            Job(DP, arm, v) for v in (1.5, 0.) for arm in ("dp_native_frozen_nbr", "dp_native_joint", "ours")])
        self.assertEqual(run.PREVIOUS.read_bytes(), prior_bytes)
        self.assertEqual(list(run.PREVIOUS.parent.iterdir()), [run.PREVIOUS])
        for task, count in (("native", 7), ("sweep", 24)):
            out = self.out[task]
            self.assertEqual(len(list(out.rglob("done.json"))), count)
            self.assertEqual(p.read(out / "status.json")["completed"], count)
            self.assertIn("50.00%", (out / "SUMMARY.md").read_text())
        self.assertEqual(p.read(self.out["native"] / "protocol.json")["t0"], .2)
        self.launched.clear()
        self.gpus.reset_mock()
        run.main(["all"])
        self.gpus.assert_not_called()
        self.assertEqual(self.launched, [])
        run.main(["sweep", "--vmins", "2.0"])
        self.assertEqual(self.launched, [Job(k, "ours", 2.) for k in ORDER])
        data = p.read(self.out["sweep"] / "SUMMARY.json")
        self.assertEqual(data["thresholds_mps"], [1.5, 0., 3., 2.])
        self.assertEqual(len(data["rows"]), 60)

    def test_partial_cell_restart_revalidates_and_preserves_old_attempt(self):
        self.fail = Job(DP, "dp_native_joint", 1.5)
        out = self.out["native"]
        cmd = ["native", "--min-speed-mps", "1.5", "--no-wait"]
        with patch.object(run, "wait_for_previous", side_effect=AssertionError), self.assertRaisesRegex(
                RuntimeError, "interrupted"):
            run.main(cmd)
        self.assertEqual(len(p.read(out / "SUMMARY.json")["rows"]), 2)
        self.assertFalse((self.fail.folder(out) / "done.json").exists())
        self.launched.clear()
        failed, self.fail = self.fail, None
        run.main(cmd)
        self.assertEqual(self.launched, [failed, Job(DP, "ours", 1.5)])
        self.assertEqual(len(list(failed.folder(out).glob("attempt_*"))), 2)
        receipt = failed.folder(out) / "done.json"
        saved = p.read(receipt)
        saved["row"]["metrics"]["score"] += 1
        relay.atomic_json(receipt, saved)
        with self.assertRaisesRegex(ValueError, "Changed result"):
            run.main(cmd)

    def test_reject_unpaired_draw_before_reporting(self):
        self.mismatch = Job(DP, "dp_native_frozen_nbr", 1.5)
        with self.assertRaisesRegex(ValueError, "First-frame"):
            run.main(["native"])
        self.assertEqual(len(p.read(self.out["native"] / "SUMMARY.json")["rows"]), 1)

    def test_read_only_wait_and_independent_locks(self):
        with patch.object(p, "read", side_effect=[dict(state="running", pairs=52),
                                                  dict(state="complete", pairs=60)]), \
                patch.object(run.time, "sleep") as sleep:
            run.wait_for_previous()
            sleep.assert_called_once()
        with ExitStack() as stack:
            run.lock_queue(stack, self.out["native"])
            run.lock_queue(stack, self.out["sweep"])
            with self.assertRaisesRegex(RuntimeError, "Already running"):
                run.lock_queue(stack, self.out["sweep"])
        with tempfile.TemporaryDirectory() as prev:
            (self.out["native"] / "queue.lock").unlink()
            os.symlink(Path(prev) / "old.lock", self.out["native"] / "queue.lock")
            with ExitStack() as stack, self.assertRaises(OSError):
                run.lock_queue(stack, self.out["native"])
            self.assertEqual(list(Path(prev).iterdir()), [])

    def test_reject_nonnumeric_negative_duplicate_nonfinite(self):
        for raw in ("-1", "nan", "inf", "1,1.0", "", "a", "0,"):
            with self.assertRaises(run.argparse.ArgumentTypeError):
                run.thresholds(raw)

    def test_interruption_pauses_later_task_without_touching_previous(self):
        prior = run.PREVIOUS.read_bytes()
        old_handler = run.signal.getsignal(run.signal.SIGTERM)

        def interrupt(*args):
            run.signal.raise_signal(run.signal.SIGTERM)

        with patch.object(run, "simulate", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            run.main(["all"])
        self.assertEqual(run.signal.getsignal(run.signal.SIGTERM), old_handler)
        self.assertEqual(p.read(self.out["sweep"] / "status.json")["state"], "failed")
        self.assertEqual(p.read(self.out["native"] / "status.json")["state"], "paused")
        self.assertEqual(run.PREVIOUS.read_bytes(), prior)
        self.assertFalse(list(self.root.rglob("done.json")))

    def test_preflight_child_code_checks_both_environments_with_cuda_hidden(self):
        import sys
        from unittest.mock import Mock

        fake = Mock()
        modules = {"scripts.ablation_1214.dp": SimpleNamespace(AblationDP=object),
                   "scripts.ablation_1214.flow": SimpleNamespace(AuditedFlow=object),
                   "flow_planner.planner": SimpleNamespace(FlowPlanner=object),
                   "evaluate_flow_score_queue": fake, "hydra": SimpleNamespace()}
        invoked = []

        def runtime(cell, ids):
            self.assertEqual(ids, ["4"])
            env = dict(FLOW_CODE="flow", FLOW_CONFIG="config", FLOW_CHECKPOINT="ckpt",
                       CUDA_VISIBLE_DEVICES="4")
            return Path(cell.key.split("_")[0]), env, self.root, None

        def simulate_imports(cmd, *, cwd, env, check):
            self.assertTrue(check)
            self.assertEqual((cwd, env["CUDA_VISIBLE_DEVICES"]), (self.root, ""))
            self.assertEqual(cmd[1], "-c")
            invoked.append(cmd[0])
            with patch.dict(os.environ, env), patch.dict(sys.modules, modules):
                exec(cmd[2], {})

        with patch.object(run.preflight, "runtime", side_effect=runtime), \
                patch.object(run.preflight.subprocess, "run", side_effect=simulate_imports):
            run.preflight.validate_env(self.cells, ["4"])
        self.assertEqual(invoked, ["dp", "flow"])
        fake.verify_flow_source.assert_called_once_with("flow")
        fake.load_flow_sampling.assert_called_once_with("config", 1.8)
        fake.native_preflight.assert_called_once_with("config", "ckpt", 1.8)
