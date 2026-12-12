"""Simulate scheduling and recovery, with no GPU, server access, or nuPlan scores."""
import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.friday_relay_1211 import relay
from scripts.multiseed_1212 import protocol as p
from scripts.multiseed_1212 import run


class MultiSeedQueueTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MULTISEED_ALLOW_BUSY", None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        for name in ("OUT", "INPUTS", "WEIGHTS", "CONFIG"):
            self.replace(p, name, root / name)
        for path in (p.WEIGHTS, p.CONFIG, root / "flow.pt", root / "flow.yaml"):
            path.write_bytes(b"synthetic")
        relay.atomic_json(p.INPUTS, {k: {} for k in p.CELLS})
        self.replace(p, "weights", lambda: "test")
        self.replace(run, "preflight", lambda *args: None)
        self.replace(run, "gpu_busy", lambda ids: [])
        self.replace(p, "reference", lambda key, *_: p.Cell(
            key, root / key / "k0", dict(planner={"test": {}}, scenario_builder={}, scenario_filter={}),
            list(range(p.assets.COHORTS[key.split("_")[1]])), 71.0,
            (root / "flow.yaml", root / "flow.pt") if key.startswith("flow_") else (), {}
        ))
        self.replace(p, "archived", self.archive)
        self.replace(p, "build", lambda cell, seed, k, out, n:
                     dict(key=cell.key, seed=seed, K=k, output_dir=str(out)))
        self.replace(p, "validate", lambda c, seed, k, out, workers: 71.0 + k / 20)
        self.replace(relay, "run_child", self.launch)
        self.launched = []
        self.fail = None

    def replace(self, obj, name, value):
        m = patch.object(obj, name, value)
        m.start()
        self.addCleanup(m.stop)

    @staticmethod
    def archive(cell, seed, k, *_):
        if seed == p.ANCHOR or (cell.key in ("dp_random_NR", "dp_hard_NR") and not k):
            return cell.ref.parent / str(seed) / f"K{k}", 71.0 + k / 20

    def launch(self, cmd, cwd, env, lock):
        cfg = p.read(cmd[-1])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertIn("flow_planner" if cfg["key"].startswith("flow") else "diffusion_planner", cmd[0])
        item = (cfg["key"], cfg["seed"], cfg["K"])
        self.launched.append(item)
        Path(cfg["output_dir"]).mkdir()
        return int(item == self.fail)

    def rows(self):
        with (p.OUT / "pairs.csv").open() as f:
            return list(csv.DictReader(f))

    def test_88_missing_then_resume_and_verify(self):
        run.run_queue(["0", "1"], None, True)
        self.assertEqual(len(self.rows()), 12)
        self.assertEqual(p.read(p.OUT / "status.json")["pending_runs"], 88)
        self.assertEqual(self.launched, [])
        run.run_queue(["0", "1"], None, False)
        self.assertEqual(len(self.launched), 88)
        self.assertEqual(len(set(self.launched)), 88)
        self.assertEqual(sum(k == 20 for _, _, k in self.launched), 48)
        self.assertEqual(len(self.rows()), 60)
        self.assertTrue(all(float(r["delta"]) == 1.0 for r in self.rows()))
        self.assertTrue(all("_val_" in key for key, _, _ in self.launched[-32:]))
        self.launched.clear()
        run.run_queue(["0", "1"], None, False)
        self.assertEqual(self.launched, [])
        p.WEIGHTS.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Frozen plan"):
            run.run_queue(["0", "1"], None, False)

    def test_partial_pair_is_not_reported_and_only_failed_arm_retries(self):
        self.fail = (p.CELLS[0], p.SEEDS[0], 20)
        with patch.object(run.traceback, "print_exc"), self.assertRaises(SystemExit):
            run.run_queue(["0", "1"], None, False)
        self.assertEqual(self.launched.count(self.fail), 2)
        self.assertEqual(len(self.rows()), 59)
        self.assertEqual(p.read(p.OUT / "status.json")["state"], "incomplete")
        self.launched.clear()
        expected = self.fail
        self.fail = None
        run.run_queue(["0", "1"], None, False)
        self.assertEqual(self.launched, [expected])
        self.assertEqual(len(self.rows()), 60)

    def test_busy_node_requires_explicit_opt_in(self):
        with patch.object(run, "gpu_busy", return_value=[{"pid": 42}]):
            with self.assertRaisesRegex(RuntimeError, "busy"):
                run.run_queue(["0", "1"], None, False)
            with patch.dict(os.environ, MULTISEED_ALLOW_BUSY="0"), self.assertRaisesRegex(RuntimeError, "busy"):
                run.run_queue(["0", "1"], None, False)
        self.assertFalse(self.launched)

    @patch.dict(os.environ, MULTISEED_ALLOW_BUSY="1")
    def test_shared_launch_checks_devices_and_runs_missing_arms(self):
        with patch.object(run, "gpu_busy", return_value=[{"pid": 42}]) as inspect:
            run.run_queue(["0", "1"], None, False)
            inspect.assert_called_once_with([0, 1])
        self.assertEqual(len(self.launched), 88)
        self.assertEqual(len(self.rows()), 60)

    @patch.dict(os.environ, MULTISEED_ALLOW_BUSY="1")
    def test_shared_launch_still_rejects_unavailable_device(self):
        with patch.object(run, "gpu_busy", side_effect=RuntimeError("unavailable")):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                run.run_queue(["0", "1"], None, False)
        self.assertFalse(self.launched)

    def test_receipt_identity_rechecked_on_resume(self):
        run.run_queue(["0", "1"], None, False)
        path = next(p.OUT.glob("runs/*/*/K*/done.json"))
        relay.atomic_json(path, dict(p.read(path), seed=0))
        with self.assertRaisesRegex(ValueError, "Unexpected receipt"):
            run.run_queue(["0", "1"], None, False)
