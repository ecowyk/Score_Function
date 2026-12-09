"""Dependency-free preparation checks; the real CPU model preflight is mocked."""

import copy
import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "prepare_nuplan_batch4096_tested", ROOT / "scripts/prepare_nuplan_batch4096.py"
)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)

OLD_SCHEDULE = '''\
def learning_rate_at_step(cfg, step, updates_per_epoch, next_lr):
    epoch = step // updates_per_epoch
    warmup = cfg["warmup_epochs"]
    if warmup == 0 or epoch >= warmup:
        return cfg["learning_rate"]
    fraction = min(1.0, epoch / max(1, warmup - 1))
    return cfg["warmup_learning_rate"] + fraction * (
        cfg["learning_rate"] - cfg["warmup_learning_rate"]
    )
'''


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(tmp, old_schedule=OLD_SCHEDULE):
    root = Path(tmp)
    source = root / "old_queue/runs/S10-G"
    score = source / "score"
    cache = root / "dataset/cache/index.json"
    write(cache, {"fixture": "cache index is checked by hash before CPU preflight"})
    code = root / "new_code"
    budget = code / "score_function/utils/training_budget.py"
    budget.parent.mkdir(parents=True)
    budget.write_bytes((ROOT / "score_function/utils/training_budget.py").read_bytes())
    for filename in ("train_score_branch.py", "scripts/train.sh", "scripts/run_nuplan_batch4096.py"):
        path = code / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture launcher; not executed\n", encoding="utf-8")
    original_code = root / "original_code"
    old_budget = original_code / "score_function/utils/training_budget.py"
    old_budget.parent.mkdir(parents=True)
    old_budget.write_text(old_schedule, encoding="utf-8")
    (original_code / "score_function/__init__.py").write_text("# Original score code\n")
    cfg = {
        "schema_version": 1,
        "method": "score_function_v1",
        "output": str(source),
        "cache": str(cache),
        "paths": {"root": str(root), "run_dir": str(source),
                  "planner_dir": "Diffusion-Planner", "devkit_dir": "nuplan-devkit"},
        "model": {"architecture": "temporal_score_function", "parameterization": "score",
                  "temporal_attention": True, "neighbor_future": False,
                  "sigma_conditioning": False, "actual_source_only_setting": [3, 7]},
        "training": {
            "batch_size": 2048, "microbatch_size": 256, "sigma": 0.1,
            "learning_rate": 5e-4, "warmup_learning_rate": 5e-5, "warmup_epochs": 5,
            "ema_decay": 0.999, "weight_decay": 0.01, "gradient_clip": 5.0,
            "lr_schedule": "constant_after_warmup", "early_stopping": False,
            "validate_every_epochs": 1, "ema_warmup": False,
            "data_augmentation": {"enabled": True, "probability": 0.5, "encoding_batch_size": 64},
            "seed": 87236, "validation_seed": 17308, "validation_repeats": 8,
            "max_epochs": 500, "minimum_epochs": 500, "minimum_updates": 244000,
        },
        "refinement": {"steps": 20, "gamma": 0.1},
    }
    info = dict(world_size=8, global_batch=2048, microbatch_per_rank=256,
                gradient_accumulation=1, updates_per_epoch=462, train_samples=947912,
                training_budget=dict(planned_epochs=529, planned_optimizer_updates=244398))
    status = dict(state="complete", epoch=529, step=244398)
    provenance = dict(sources=prepare.sources(original_code), cache_sha256=prepare.digest(cache))
    for filename, value in (("config.json", cfg), ("model_info.json", info),
                            ("status.json", status), ("provenance.json", provenance)):
        write(score / filename, value)
    args = Namespace(source_run=source, experiment=root / "batch4096_experiment",
                     source_code=[original_code], python="fixture-python")
    return args, code, cfg, info, provenance


class PrepareNuplanBatch4096Tests(unittest.TestCase):
    def cpu_success(self, command, **kwargs):
        self.assertEqual(command[:2], ["fixture-python", "-c"])
        self.assertEqual(command[2], prepare.PREFLIGHT)
        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        compile(command[2], "CPU_PREFLIGHT", "exec")
        config = prepare.read(command[3])
        budget = prepare.budget_module(ROOT / "score_function/utils/training_budget.py")
        report = dict(budget=budget.training_budget(config["training"], 947912),
                      parameters=123, cache_sha256=command[4], world_size=8,
                      gradient_accumulation=1)
        return subprocess.CompletedProcess(command, 0, "CPU fixture\n" + json.dumps(report), "")

    def run_prepare(self, args, code, result=None):
        callback = result or self.cpu_success
        with patch.object(prepare, "CODE", code), patch.object(
            prepare.subprocess, "run", side_effect=callback
        ) as process, redirect_stdout(io.StringIO()):
            plan = prepare.prepare(args)
        self.assertEqual(process.call_count, 1)
        return plan

    def test_inherits_actual_config_and_preserves_original_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, code, original, _, provenance = fixture(tmp)
            source_files = {p: p.read_bytes() for p in args.source_run.rglob("*") if p.is_file()}
            original_copy = copy.deepcopy(original)
            plan = self.run_prepare(args, code)
            config = prepare.read(args.experiment / "config.json")
            expected = copy.deepcopy(original_copy)
            expected["training"].update(prepare.CHANGES)
            expected["output"] = expected["paths"]["run_dir"] = str(args.experiment / "runs/S10-G-b4096")
            self.assertEqual(config, expected)
            self.assertEqual(original, original_copy)
            self.assertEqual(config["training"]["seed"], 87236)
            self.assertEqual(config["training"]["validation_seed"], 17308)
            self.assertEqual(config["training"]["warmup_epochs"], 5)
            self.assertEqual(config["training"]["lr_reference_updates_per_epoch"], 462)
            self.assertEqual(plan["training_budget"]["planned_optimizer_updates"], 244398)
            self.assertEqual(plan["training_budget"]["planned_epochs"], 1058)
            self.assertEqual(plan["training_budget"]["updates_per_epoch"], 231)
            self.assertEqual(plan["source_changes"], ["utils/training_budget.py"])
            self.assertTrue(plan["from_scratch"])
            self.assertTrue(plan["lr_equal_at_every_optimizer_step"])
            self.assertEqual(plan["evaluation_checkpoint"], "score/final_ema.pt")
            self.assertEqual(plan["reference_cache_sha256"], provenance["cache_sha256"])
            self.assertTrue((args.experiment / "run.py").is_file())
            self.assertEqual({p: p.read_bytes() for p in source_files}, source_files)
            self.assertEqual(prepare.sources(args.source_code[0]), provenance["sources"])

    def test_existing_destination_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, code, _, _, _ = fixture(tmp)
            args.experiment.mkdir()
            marker = args.experiment / "keep.txt"
            marker.write_text("do not change")
            with patch.object(prepare, "CODE", code), self.assertRaises(FileExistsError):
                prepare.prepare(args)
            self.assertEqual(marker.read_text(), "do not change")
            self.assertEqual(list(args.experiment.iterdir()), [marker])

    def test_incomplete_source_is_rejected_before_creating_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, code, _, _, _ = fixture(tmp)
            write(args.source_run / "score/status.json", dict(state="running", epoch=528, step=244000))
            with patch.object(prepare, "CODE", code), self.assertRaisesRegex(ValueError, "completed"):
                prepare.prepare(args)
            self.assertFalse(args.experiment.exists())

    def test_wrong_source_batch_accounting_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, code, _, info, _ = fixture(tmp)
            info["gradient_accumulation"] = 2
            write(args.source_run / "score/model_info.json", info)
            with patch.object(prepare, "CODE", code), self.assertRaisesRegex(ValueError, "gradient_accumulation"):
                prepare.prepare(args)
            self.assertFalse(args.experiment.exists())

    def test_changed_cache_is_rejected_before_creating_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, code, original, _, _ = fixture(tmp)
            Path(original["cache"]).write_text("changed after original training")
            with patch.object(prepare, "CODE", code), self.assertRaisesRegex(ValueError, "cache index"):
                prepare.prepare(args)
            self.assertFalse(args.experiment.exists())

    def test_failed_cpu_preflight_does_not_publish_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, code, _, _, _ = fixture(tmp)
            def failure(command, **kwargs):
                return subprocess.CompletedProcess(command, 1, "CPU preflight started\n", "fixture failure\n")
            with self.assertRaisesRegex(RuntimeError, "CPU preflight failed"):
                self.run_prepare(args, code, failure)
            self.assertFalse((args.experiment / "plan.json").exists())
            self.assertFalse((args.experiment / "run.py").exists())
            self.assertIn("fixture failure", (args.experiment / "preflight.log").read_text())
            self.assertIn("CPU preflight failed", prepare.read(args.experiment / "prepare_failure.json")["error"])

    def test_original_lr_mismatch_is_rejected_before_cpu_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            schedule = OLD_SCHEDULE.replace(
                '    epoch = step // updates_per_epoch',
                '    if step == 244397:\n        return 0.000123\n    epoch = step // updates_per_epoch',
            )
            args, code, _, _, _ = fixture(tmp, schedule)
            with patch.object(prepare, "CODE", code), patch.object(prepare.subprocess, "run") as process:
                with self.assertRaisesRegex(ValueError, "optimizer step 244397"):
                    prepare.prepare(args)
                process.assert_not_called()
            self.assertFalse((args.experiment / "plan.json").exists())
            self.assertTrue((args.experiment / "prepare_failure.json").exists())

    def test_supports_s05g_from_target_sigma_and_4gpu_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, code, _, _, _ = fixture(tmp)
            args.target_sigma = 0.05
            plan = self.run_prepare(args, code)
            config = prepare.read(args.experiment / "config.json")
            self.assertEqual(config["training"]["sigma"], 0.05)
            self.assertEqual(plan["name"], "nuplan-S05-G-b4096-u244398")
            self.assertEqual(plan["run"], str((args.experiment / "runs/S05-G-b4096").resolve()))
            self.assertEqual(plan["config_changes"]["sigma"], 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            args, code, cfg, info, _ = fixture(tmp)
            cfg["training"]["sigma"] = 0.05
            info["world_size"] = 4
            info["gradient_accumulation"] = 2
            write(args.source_run / "score/config.json", cfg)
            write(args.source_run / "score/model_info.json", info)
            plan = self.run_prepare(args, code)
            config = prepare.read(args.experiment / "config.json")
            self.assertEqual(config["training"]["sigma"], 0.05)
            self.assertEqual(plan["name"], "nuplan-S05-G-b4096-u244398")
            self.assertNotIn("sigma", plan["config_changes"])


if __name__ == "__main__":
    unittest.main()
