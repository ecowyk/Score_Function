"""CPU integration checks for final-EMA export using small, real Torch checkpoints."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_nuplan_batch4096.py"
SPEC = importlib.util.spec_from_file_location("nuplan_batch4096_export_runner", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "CPU PyTorch is required for checkpoint export integration")
class ExportIntegrationTests(unittest.TestCase):
    def prepare_checkpoint(self, root):
        import torch
        from score_function.utils.config import load_config
        from score_function.utils.train_utils import training_signature
        from score_function.utils.training_budget import training_budget

        experiment, run = root / "experiment", root / "run"
        experiment.mkdir()
        score = run / "score"
        score.mkdir(parents=True)
        planner = {"name": "synthetic_frozen_planner", "sha256": "synthetic-weight-hash"}
        normalizer = {"mean": [0.0] * 4, "std": [1.0] * 4}
        cache = root / "cache.json"
        cache.write_text(json.dumps({
            "schema_version": 1, "method": "score_function_v1", "shards": [],
            "metadata": {"planner": planner, "ego_normalizer": normalizer},
        }))
        config_path = experiment / "config.json"
        config = json.loads((ROOT / "configs/score_function.json").read_text())
        config["paths"].update(root=str(root), run_dir=str(run), cache=str(cache))
        config["model"]["temporal_attention"] = True
        config["training"].update(
            sigma=0.1, batch_size=4096, microbatch_size=512, minimum_updates=244398,
            max_epochs=1058, lr_reference_updates_per_epoch=462, validate_every_epochs=2,
        )
        config_path.write_text(json.dumps(config))
        config = load_config(config_path)
        config_path.write_text(json.dumps(config))
        sources, cache_sha = runner.source_hashes(ROOT), runner.digest(cache)
        signature = training_signature(config, cache_sha, 8)
        budget = training_budget(config["training"], 947912)
        plan = {
            "code": str(ROOT), "config": str(config_path), "run": str(run),
            "world_size": 8, "expected": dict(runner.EXPECTED), "code_sha256": sources,
            "launcher_sha256": {name: runner.digest(ROOT / name) for name in (
                "train_score_branch.py", "scripts/train.sh",
            )},
            "config_sha256": runner.digest(config_path), "reference_cache_sha256": cache_sha,
            "runner_sha256": runner.digest(SCRIPT),
        }
        (experiment / "plan.json").write_text(json.dumps(plan))
        provenance = {"sources": sources, "signature": signature, "cache_sha256": cache_sha}
        info = {key: plan["expected"][key] for key in (
            "train_samples", "global_batch", "microbatch_per_rank",
            "gradient_accumulation", "updates_per_epoch",
        )}
        info.update(world_size=8, training_budget=budget)
        status = {
            "state": "complete", "termination": "epoch_budget_exhausted",
            "epoch": 1058, "step": 244398, "sample_presentations": 1001054208,
            "training_budget": budget,
        }
        checkpoint = {
            "schema_version": 1, "method": config["method"], "config": config,
            "sources": sources, "signature": signature, "sigma_score": 0.1,
            "planner": planner, "ego_normalizer": normalizer,
            "score_branch": {"weight": torch.tensor([1.0, 2.0])},
            "ema_branch": {"weight": torch.tensor([-3.0, 4.0])},
            "ranks": [{} for _ in range(8)], "epoch": 1058, "step": 244398,
            "cursor": 0, "finished": True, "termination": "epoch_budget_exhausted",
            "sample_presentations": 1001054208, "training_budget": budget,
        }
        for name, value in (("config", config), ("model_info", info),
                            ("provenance", provenance), ("status", status)):
            (score / f"{name}.json").write_text(json.dumps(value))
        torch.save(checkpoint, score / "last.pt")
        return experiment, score, checkpoint

    def export(self, experiment):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--experiment", str(experiment), "--export-only"],
            cwd=ROOT, text=True, capture_output=True,
        )

    def test_exports_final_ema_not_raw_and_is_idempotent(self):
        import torch
        from score_function.utils.train_utils import load_tensor

        with tempfile.TemporaryDirectory() as temporary:
            experiment, score, checkpoint = self.prepare_checkpoint(Path(temporary))
            result = self.export(experiment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            exported = load_tensor(score / "final_ema.pt")
            self.assertEqual(exported["weight_kind"], "ema")
            self.assertEqual((exported["epoch"], exported["step"]), (1058, 244398))
            self.assertTrue(torch.equal(exported["score_branch"]["weight"],
                                        checkpoint["ema_branch"]["weight"]))
            self.assertFalse(torch.equal(exported["score_branch"]["weight"],
                                         checkpoint["score_branch"]["weight"]))
            original_hash = runner.digest(score / "final_ema.pt")
            result = self.export(experiment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(runner.digest(score / "final_ema.pt"), original_hash)
            receipt = json.loads((score / "final_ema_export.json").read_text())
            self.assertEqual(receipt["sample_presentations"], 1001054208)
            self.assertEqual(receipt["final_ema_sha256"], original_hash)

    def test_rejects_incomplete_and_wrong_step_checkpoints(self):
        import torch

        for change, message in (({"finished": False}, "did not complete"),
                                ({"step": 244397}, "epoch/step/cursor mismatch")):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                experiment, score, checkpoint = self.prepare_checkpoint(Path(temporary))
                checkpoint.update(change)
                torch.save(checkpoint, score / "last.pt")
                result = self.export(experiment)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse((score / "final_ema.pt").exists())

    def test_rejects_nonfinite_ema(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            experiment, score, checkpoint = self.prepare_checkpoint(Path(temporary))
            checkpoint["ema_branch"]["weight"][0] = float("nan")
            torch.save(checkpoint, score / "last.pt")
            result = self.export(experiment)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Invalid final EMA tensor", result.stderr)
            self.assertFalse((score / "final_ema.pt").exists())

    def test_refuses_to_overwrite_existing_different_weights(self):
        import torch
        from score_function.utils.train_utils import load_tensor

        with tempfile.TemporaryDirectory() as temporary:
            experiment, score, _ = self.prepare_checkpoint(Path(temporary))
            result = self.export(experiment)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            target = score / "final_ema.pt"
            exported = load_tensor(target)
            exported["score_branch"]["weight"] = torch.tensor([99.0, 99.0])
            torch.save(exported, target)
            modified_hash = runner.digest(target)
            result = self.export(experiment)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("different weights; refusing overwrite", result.stderr)
            self.assertEqual(runner.digest(target), modified_hash)


if __name__ == "__main__":
    unittest.main()
