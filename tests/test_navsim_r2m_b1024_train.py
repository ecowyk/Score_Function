import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_navsim_r2m_b1024 as launcher


class R2mBatchComparisonTests(unittest.TestCase):
    def setUp(self):
        self.base = launcher.read_json(launcher.RECIPES / "navsim_chainflow_b512_e100_R2m.json")
        self.recipe = launcher.read_json(launcher.CONFIG)

    def test_only_batch_and_epoch_based_intervals_change(self):
        self.assertEqual(launcher.run_config(self.base, self.recipe), self.recipe)
        expected = self.base.copy()
        for name in ("global_batch_size", "epochs", "warmup_epochs", "checkpoint_start_epoch",
                     "checkpoint_every_epochs"):
            expected[name] *= 2
        expected["lr_milestones"] = [epoch * 2 for epoch in self.base["lr_milestones"]]
        self.assertEqual(expected, self.recipe)
        result = launcher.budget(self.recipe, 85109)
        self.assertEqual((result["gradient_accumulation"], result["updates_per_epoch"]), (4, 83))
        self.assertEqual((result["optimizer_updates"], result["warmup_updates"],
                          result["lr_decay_updates"], result["sample_presentations"]),
                         (16600, 664, [11620], 16998400))

    def test_server_entrypoint_preserves_full_config_and_resume_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache, reference, worktree = root / "cache", root / "b512", root / "patched-server"
            source = worktree / "score_function/navsim_chainflow/train.py"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"test trainer")
            reference.mkdir()
            cache.mkdir()
            signature = {"navsim_chainflow/train.py": hashlib.sha256(source.read_bytes()).hexdigest()}
            protocol = {"cache_fingerprint": "test-cache", "source_identity": signature}
            base = dict(self.base, server_only=1)
            (reference / "run.json").write_text(json.dumps({
                "signature": launcher.REFERENCE_SIGNATURE, "config": base, "protocol": protocol,
            }))
            (cache / "TRAINING_READY.json").write_text(json.dumps({
                "cache_fingerprint": "test-cache", "counts": {"train": 85109, "val": 18179},
            }))
            output = root / "b1024"
            argv = ["launcher", "train", "--trainer-root", str(worktree), "--reference-run", str(reference),
                    "--cache-dir", str(cache), "--output", str(output), "--python", sys.executable]

            def train_command(command, cwd, env, check):
                cfg = launcher.read_json(Path(command[command.index("--config") + 1]))
                self.assertEqual(cfg, dict(self.recipe, server_only=1))
                self.assertEqual(cwd, worktree)
                self.assertEqual(env["PYTHONPATH"].split(":")[0], str(worktree))
                self.assertTrue(check)
                self.assertIn("--nproc_per_node=8", command)
                self.assertEqual("--resume" in command, argv[1] == "resume")
                output.mkdir(exist_ok=True)
                (output / "final_ema.pt").write_bytes(b"test ema")
                (output / "run.json").write_text(json.dumps({
                    "signature": "new", "config": cfg, "protocol": protocol, "updates_per_epoch": 83,
                    "gradient_accumulation": 4, "planned_optimizer_updates": 16600,
                }))
                (output / "TRAINING_COMPLETE.json").write_text(json.dumps({
                    "signature": "new", "epochs": 200, "final_ema_sha256": hashlib.sha256(b"test ema").hexdigest(),
                }))
                history = [{"step": epoch * 83} for epoch in range(1, 201)]
                (output / "history.json").write_text(json.dumps(history))

            with patch.object(sys, "argv", argv), patch.object(launcher.subprocess, "run", side_effect=train_command) as mock:
                launcher.main()
                argv[1] = "resume"
                launcher.main()
                source.write_bytes(b"unpatched or changed trainer")
                with self.assertRaises(SystemExit):
                    launcher.main()
                self.assertEqual(mock.call_count, 2)
            self.assertEqual(list(reference.iterdir()), [reference / "run.json"])


if __name__ == "__main__":
    unittest.main()
