"""Offline tests. No model, GPUs, test databases or network required."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import fd_checkpoint as checkpoint, launch
else:
    import fd_checkpoint as checkpoint
    import launch


class LaunchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tokens = re.findall(r'^  - "?([0-9a-f]{16})"?$', launch.SPLIT.read_text(), re.M)

    def test_hard_split(self):
        launch.validate(self.tokens)
        launch.validate(self.tokens[::-1])
        for replacement in [self.tokens[0], "0" * 16]:
            with self.assertRaises(ValueError):
                launch.validate(self.tokens[:-1] + [replacement])

    def test_weight_download_and_corruption(self):
        path = self.root / "weights"
        data = b"abc"
        expected = hashlib.sha1(b"blob 3\0abc").hexdigest()
        with patch.object(checkpoint, "SIZE", 3), patch.object(checkpoint, "BLOB", expected), \
                patch.object(checkpoint.urllib.request, "urlopen", return_value=io.BytesIO(data)) as get:
            with self.assertRaises(FileNotFoundError):
                checkpoint.ensure_checkpoint(path, download=False)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(checkpoint.ensure_checkpoint(path), hashlib.sha256(data).hexdigest())
            for corrupt in (b"ab", b"abd"):
                path.write_bytes(corrupt)
                with self.assertRaises(ValueError):
                    checkpoint.ensure_checkpoint(path)
                self.assertEqual(path.read_bytes(), corrupt)
            get.assert_called_once()

    def test_first_frame_audit(self):
        (self.root / "audit").mkdir()
        token = self.tokens[0]
        path = self.root / "audit" / (token + ".json")
        row = dict(token=token, seed=520, steps=8, post_mode=0, poses=40, states=41,
                   checkpoint_blob=checkpoint.BLOB, xy_yaw_sha256="a" * 64)
        launch.write(path, row)
        self.assertEqual(launch.audit(self.root, [token]), {token: "a" * 64})
        with self.assertRaises(ValueError):
            launch.audit(self.root, self.tokens)
        for key, value in [("seed", 521), ("steps", 7), ("states", 81), ("post_mode", 1),
                           ("checkpoint_blob", ""), ("xy_yaw_sha256", "bad")]:
            launch.write(path, {**row, key: value})
            with self.assertRaises(ValueError):
                launch.audit(self.root, [token])

    def run_queue(self, commands, fail=False):
        def job(entry, db, out, mode, smoke, ckpt, workers):
            return {"scenario_filter": {"scenario_tokens": self.tokens[:1] if smoke else self.tokens}}

        def simulate(cmd, env, stdout, stderr):
            out = Path(stdout.name).parent
            protocol = json.loads((out / "protocol.json").read_text())
            commands.append((protocol["stage"], protocol["mode"], env["CUDA_VISIBLE_DEVICES"]))
            return SimpleNamespace(returncode=1 if fail else 0)

        def result(out, mode, tokens):
            return dict(score=70, pairs=[["log", t] for t in tokens], paper_score=71, delta_vs_paper=-1)

        omega = SimpleNamespace(OmegaConf=SimpleNamespace(create=lambda x: x, save=lambda *a: None))
        paths = self.root / "entry", self.root / "test", self.root
        with patch.object(sys, "argv", ["launch.py", "--gpus", "3,5"]), \
                patch.dict(sys.modules, {"omegaconf": omega}), \
                patch.object(launch, "configure", return_value=paths), \
                patch.object(launch, "ensure_checkpoint", return_value="hash"), \
                patch.object(launch, "preflight", return_value={}), \
                patch.object(launch, "make_job", side_effect=job), \
                patch.object(launch.subprocess, "run", side_effect=simulate), \
                patch.object(launch, "audit", return_value={self.tokens[0]: "a" * 64}), \
                patch.object(launch, "evaluate", side_effect=result), \
                contextlib.redirect_stdout(io.StringIO()):
            launch.main()

    def test_queue(self):
        commands = []
        self.run_queue(commands)
        self.assertEqual(commands, [("smoke", "NR", "3"), ("smoke", "R", "3"),
                                    ("full", "NR", "3,5"), ("full", "R", "3,5")])
        summary = json.loads(next(self.root.glob("flowdrive_k0/*/summary.json")).read_text())
        self.assertTrue(summary["full_R"]["smoke_first_frame_bitwise_match"])
        self.assertNotIn("pairs", summary["full_NR"])

    def test_failed_smoke_stops_queue(self):
        commands = []
        with self.assertRaises(RuntimeError):
            self.run_queue(commands, fail=True)
        self.assertEqual(commands, [("smoke", "NR", "3")])
        self.assertFalse(list(self.root.rglob("summary.json")))


if __name__ == "__main__":
    unittest.main()
