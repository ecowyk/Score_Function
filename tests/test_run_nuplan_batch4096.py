"""Stdlib checks for the isolated 8-GPU launcher; no GPU jobs are started."""

import argparse
import fcntl
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_nuplan_batch4096.py"
SPEC = importlib.util.spec_from_file_location("run_nuplan_batch4096", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def fixture(root):
    code, experiment = root / "code", root / "experiment"
    (code / "score_function").mkdir(parents=True)
    (code / "scripts").mkdir()
    (code / "score_function/__init__.py").write_text("# frozen\n")
    (code / "train_score_branch.py").write_text("# entry\n")
    (code / "scripts/train.sh").write_text("# launcher\n")
    experiment.mkdir()
    cache, config_path, run = root / "cache.json", experiment / "config.json", root / "run"
    cache.write_text('{"schema_version":1}\n')
    cfg = {
        "paths": {"root": str(root), "run_dir": str(run)},
        "output": str(run), "cache": str(cache),
        "training": {
            "batch_size": 4096, "microbatch_size": 512, "early_stopping": False,
            "max_epochs": 1058, "minimum_updates": 244398,
        },
    }
    config_path.write_text(json.dumps(cfg))
    plan = {
        "code": str(code), "config": str(config_path), "run": str(run),
        "world_size": 8, "expected": dict(runner.EXPECTED),
        "code_sha256": runner.source_hashes(code),
        "launcher_sha256": {name: runner.digest(code / name) for name in (
            "train_score_branch.py", "scripts/train.sh",
        )},
        "config_sha256": runner.digest(config_path),
        "reference_cache_sha256": runner.digest(cache),
    }
    (experiment / "plan.json").write_text(json.dumps(plan))
    args = argparse.Namespace(experiment=experiment, python="/selected/python",
                              gpus="0,1,2,3,4,5,6,7", resume=False, export_only=False)
    return plan, args


class RunnerTests(unittest.TestCase):
    def test_eight_unique_gpu_ids(self):
        self.assertEqual(runner.gpu_ids("7,6,5,4,3,2,1,0"), list(reversed(range(8))))
        for value in ("0,1", "0,1,2,3,4,5,6,6", "0,1,2,3,4,5,6,-1", "0,1,2,3,4,5,6, 7"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                runner.gpu_ids(value)

    def test_source_launcher_config_and_cache_drift_are_rejected(self):
        for relative in ("code/score_function/__init__.py", "code/scripts/train.sh",
                         "experiment/config.json", "cache.json"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                plan, _ = fixture(root)
                runner.verify_inputs(plan)
                with (root / relative).open("a") as stream:
                    stream.write("\n# changed\n")
                with self.assertRaises(ValueError):
                    runner.verify_inputs(plan)

    def test_old_floor_cannot_silently_shorten_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan, _ = fixture(Path(temporary))
            config = runner.read(plan["config"])
            config["training"].update(max_epochs=500, minimum_updates=244000)
            Path(plan["config"]).write_text(json.dumps(config))
            plan["config_sha256"] = runner.digest(plan["config"])
            with self.assertRaisesRegex(ValueError, "optimizer update budget"):
                runner.verify_inputs(plan)

    def test_fresh_existing_run_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan, args = fixture(Path(temporary))
            (Path(plan["run"]) / "score").mkdir(parents=True)
            with patch.object(runner.subprocess, "run") as launch:
                with self.assertRaises(FileExistsError):
                    runner.run(args)
            launch.assert_not_called()

    def test_failed_training_never_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, args = fixture(Path(temporary))
            with patch.object(runner.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "train")) as launch:
                with self.assertRaises(subprocess.CalledProcessError):
                    runner.run(args)
            self.assertEqual(launch.call_count, 1)

    def test_selected_python_eight_gpus_and_cpu_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan, args = fixture(Path(temporary))
            with patch.dict(runner.os.environ, {"RANK": "3", "TORCHELASTIC_RUN_ID": "stale"}), \
                    patch.object(runner.subprocess, "run") as launch:
                runner.run(args)
            self.assertEqual(launch.call_count, 2)
            training, exporting = launch.call_args_list
            self.assertEqual(training.args[0], [
                "bash", str(Path(plan["code"]) / "scripts/train.sh"),
                "--python", args.python, "--gpus", args.gpus,
                "--config", plan["config"], "--progress", "off",
            ])
            self.assertNotIn("RANK", training.kwargs["env"])
            self.assertNotIn("TORCHELASTIC_RUN_ID", training.kwargs["env"])
            self.assertEqual(exporting.args[0][0], args.python)
            self.assertEqual(exporting.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(json.loads(exporting.kwargs["input"])["plan"], plan)

    def test_export_only_does_not_train(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, args = fixture(Path(temporary))
            args.export_only = True
            with patch.object(runner.subprocess, "run") as launch:
                runner.run(args)
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(launch.call_args.args[0][1], "-c")

    def test_lock_prevents_duplicate_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, args = fixture(Path(temporary))
            with (args.experiment / "run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(runner.subprocess, "run") as launch:
                    with self.assertRaisesRegex(RuntimeError, "already running"):
                        runner.run(args)
                launch.assert_not_called()

    def test_export_worker_compiles(self):
        compile(runner.EXPORT_WORKER, "<final_ema_export>", "exec")


if __name__ == "__main__":
    unittest.main()
