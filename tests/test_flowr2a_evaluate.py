"""CPU-only archived trajectory / pair / resume tests. No upstream agents needed."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from score_function.navsim_flowr2a import evaluate as ev


def original(token, name="DiffusionDrive"):
    return {
        "token": token,
        "log": "trip",
        "metrics": {"0": {"score": ev.REFERENCE[name][0] / 100}},
        "trajectories": {
            "0": [[ev.REFERENCE[name][0] / 100, t, 0.1] for t in range(8)],
            "20": [[100.0, 0.0, 0.0]] * 8,
        },
    }


def write(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fake_score(metric, poses):
    return {k: float(poses[0, 0]) for k in ev.METRICS}


class FakeRefiner:
    def refine(self, poses, scene, ego, k):
        assert k == 20 and scene.shape == (64, 256) and ego.shape == (256,)
        poses[:, 0] += 0.01  # even an in-place refiner must not modify K0
        return poses


class TestPaired(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        task = patch.multiple(ev, TOTAL=2, NAVTEST_TOKEN_DIGEST=ev.digest_tokens(["a", "b"]))
        task.start()
        self.addCleanup(task.stop)
        self.dd = root / "archives" / "any" / "dd.jsonl"
        write(self.dd, original("a"), original("b"))
        self.traj = root / "e2e_baselines" / "TrajDiff" / "navtest"
        for i, t in enumerate("ab"):
            write(self.traj / f"part-{i}" / "scenes.jsonl", original(t, "TrajDiff"))
        (root / "dd_score_e200_eval_latest.txt").write_text(str(self.dd))
        self.cache = SimpleNamespace(metric_cache_paths={"a": self.dd, "b": self.dd}, get_from_token=lambda t: t)
        self.args = SimpleNamespace(
            output=root / "out",
            exp_root=root,
            metric_cache=root,
            devkit_root=root,
            dd_starts=None,
            trajdiff_starts=None,
        )

    def inputs(self):
        with (
            patch.object(ev, "make_scorer", return_value=(self.cache, fake_score)),
            patch.object(ev, "scoring_identity", return_value={"test": 1}),
        ):
            return ev.check_inputs(self.args)

    def test_discovery_k0_only_and_frozen_input_hash(self):
        records, inputs = self.inputs()
        self.assertEqual(inputs["archives"]["DiffusionDrive"]["source"], str(self.dd))
        self.assertEqual(inputs["archives"]["TrajDiff"]["source"], str(self.traj))
        self.assertEqual(records["b"]["TrajDiff"]["poses"].dtype, np.float64)
        self.assertEqual(records["a"]["DiffusionDrive"]["poses"].tolist(), original("a")["trajectories"]["0"])
        self.inputs()  # identical rerun
        r = original("b")
        r["trajectories"]["0"][1][1] += 0.1
        write(self.dd, original("a"), r)
        with self.assertRaisesRegex(ValueError, "differs"):
            self.inputs()

    def test_fail_closed_if_invalid_or_imprecise(self):
        a, b = original("a"), original("b")
        for rows in (
            (a,),
            (a, a),
            (a, original("c")),
            (a, dict(b, trajectory_dtype="float32")),
            (a, dict(b, valid=False)),
            (a, dict(b, metrics={"0": {"score": 0.9}})),
            (a, dict(b, metrics={"0": {"score": float("nan")}})),
        ):
            write(self.dd, *rows)
            with self.assertRaises(ValueError):
                ev.read_starts("DiffusionDrive", self.dd)

    def test_saved_k0_replay(self):
        rows, _ = self.inputs()
        rows["a"]["TrajDiff"]["metrics"]["score"] = 0.1
        with self.assertRaisesRegex(ValueError, "TrajDiff/a: K0 replay"):
            ev.replay("a", rows["a"], self.cache, fake_score)

    def test_two_shards_recovery_summary_and_corruption(self):
        rows, _ = self.inputs()
        features = {"scene": torch.ones(64, 256), "ego": torch.ones(256)}
        with self.assertRaisesRegex(ValueError, "incomplete"):
            ev.summarize(self.root, rows, 2)
        for i, (token, starts) in enumerate(rows.items()):
            row = ev.paired_record(token, starts, self.cache, fake_score, FakeRefiner(), features)
            row["sha256"] = ev.fingerprint(row)
            path = self.root / f"paired-{i:04d}.jsonl"
            write(path, row)
            size = path.stat().st_size
            with path.open("ab") as stream:
                stream.write(b'{"unfin')
            resumed = list(ev.read_shard(path, {token: starts}, resume=True, cache=self.cache))
            self.assertEqual(len(resumed), 1)
            self.assertEqual(path.stat().st_size, size)
        summary = ev.summarize(self.root, rows, 2)
        self.assertEqual(summary["count"], 2)
        for name, arm in summary["planners"].items():
            self.assertAlmostEqual(arm["delta_vs_k0"], 1.0)
            self.assertEqual(arm["improved"], 2)
            self.assertAlmostEqual(arm["k0"], ev.REFERENCE[name][0])
        row["metric_cache_sha256"] = "changed"
        write(path, row)
        with self.assertRaisesRegex(ValueError, "changed"):
            ev.summarize(self.root, rows, 2)

    def test_worker_aligns_features_by_token_and_resumes(self):
        from score_function.navsim_flowr2a import cache, runtime

        rows, _ = self.inputs()
        self.args.cache_dir = self.root / "cache"
        self.args.checkpoint = self.root / "final_ema.pt"
        self.args.checkpoint.write_bytes(b"checkpoint")
        navtest = self.args.cache_dir / "navtest"
        navtest.mkdir(parents=True)
        ev.atomic_json(navtest / "tokens.json", ["b", "a"])
        np.save(navtest / "scene.npy", np.zeros((2, 64, 256), np.float16))
        np.save(navtest / "ego.npy", np.full((2, 256), [[0.0], [1.0]], np.float16))
        ids = {
            "cache_fingerprint": "training",
            "navtest_fingerprint": "test",
            "conditioner_identity": {"source": "test"},
        }
        ev.atomic_json(
            self.args.cache_dir / "manifest.json",
            dict(
                ids,
                schema=cache.SCHEMA,
                normalizer={"mean": [0.0] * 4, "std": [1.0] * 4},
                splits={"navtest": {"num_records": 2}},
            ),
        )
        request = {
            "seed": 20260922,
            "runtime": {},
            "cache": ids,
            "checkpoint": {"sha256": ev.sha256(self.args.checkpoint), "signature": "sign"},
        }
        refiner = Mock(training_signature="sign", weight_kind="ema", epoch=100, gamma=0.1, sigma=0.1)
        refiner.refine.side_effect = FakeRefiner().refine
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with (
            patch.object(torch.cuda, "set_device"),
            patch.object(ev, "execution_identity", return_value={}),
            patch.object(ev, "make_scorer", return_value=(self.cache, fake_score)),
            patch.object(runtime.FlowR2ARefiner, "from_checkpoint", return_value=refiner),
        ):
            ev.run_shard(0, self.args, request, rows)
            ev.run_shard(0, self.args, request, rows)
        self.assertEqual([call.args[2][0] for call in refiner.refine.call_args_list], [1, 1, 0, 0])
        self.assertEqual(ev.summarize(self.args.output, rows, 1)["count"], 2)

    def test_require_completed_r2m(self):
        recipe = ev.read_json(
            Path(ev.__file__).resolve().parents[2] / "configs/navsim_flowr2a_b512_e100_R2m.json"
        )
        final = self.root / "final_ema.pt"
        final.write_bytes(b"final")
        protocol = {"cache_fingerprint": "test"}
        signature = ev.fingerprint(protocol)
        ev.atomic_json(
            self.root / "run.json",
            {
                "config": recipe,
                "signature": signature,
                "protocol": protocol,
                "global_batch": 512,
                "updates_per_epoch": 166,
                "planned_optimizer_updates": 16600,
            },
        )
        ev.atomic_json(
            self.root / "TRAINING_COMPLETE.json",
            {"epochs": 100, "signature": signature, "step": 16600, "final_ema_sha256": ev.sha256(final)},
        )
        self.assertEqual(ev.checkpoint_info(final, "test")["signature"], signature)
        with self.assertRaisesRegex(ValueError, "B512"):
            ev.checkpoint_info(final, "other")
        final.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "B512"):
            ev.checkpoint_info(final, "test")
