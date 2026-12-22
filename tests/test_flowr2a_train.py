"""Synthetic R2m tests: schedule boundaries, token augmentation, DDP, exact resume."""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from score_function.navsim_flowr2a import train
from score_function.navsim_flowr2a.model import FlowR2AScore
from score_function.navsim_flowr2a.runtime import FlowR2ARefiner
from score_function.utils.train_utils import file_hash, load_tensor, read_json

IDENTITY = {"condition": "synthetic", "sha256": "a" * 64}


class TinyData:
    manifest: ClassVar[dict] = {
        "normalizer": {"mean": [3.0, 0.0, 0.0, 0.0], "std": [8.0, 2.0, 1.0, 1.0]},
        "cache_fingerprint": "b" * 64,
        "conditioner_identity": IDENTITY,
    }

    def __init__(self, split):
        self.tokens = [f"{split}-{i}" for i in range(9 if split == "train" else 3)]

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        g = torch.Generator().manual_seed(index)
        return {
            "scene": torch.randn(64, 256, generator=g),
            "ego": torch.randn(256, generator=g),
            "target": torch.randn(8, 4, generator=g),
            "token": self.tokens[index],
        }


def tiny_config():
    cfg = read_json(train.DEFAULT_CONFIG)
    cfg.update(
        epochs=3,
        global_batch_size=4,
        microbatch_size=1,
        num_workers=0,
        validation_repeats=2,
        warmup_epochs=1,
        lr_milestones=[2],
        diagnostic_train_samples=3,
        checkpoint_every_epochs=1,
        checkpoint_start_epoch=1,
    )
    cfg["model"].update(hidden_dim=12, num_heads=3, pre_dilations=[1], post_dilations=[2])
    return cfg


def tiny_train(output, *, resume=False, cfg=None):
    with patch.object(train, "load_training_data", return_value=(TinyData("train"), TinyData("val"))):
        train.train(None, output, cfg or tiny_config(), "cpu", resume=resume)


def train_rank(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "gloo").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        tiny_train(root / "distributed")
        tiny_train(root / "distributed", resume=True)
    finally:
        dist.destroy_process_group()


class FlowTrainTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_recipe(self):
        cfg = read_json(train.DEFAULT_CONFIG)
        train.check_config(cfg)
        batch = cfg["global_batch_size"]
        updates = 85109 // batch
        self.assertEqual((batch, batch // (8 * cfg["microbatch_size"]), updates), (512, 2, 166))
        self.assertEqual(updates * cfg["epochs"], 16600)
        for step, target in ((0, 2e-10), (663, 2e-4), (664, 2e-4), (11619, 2e-4), (11620, 2e-5), (16599, 2e-5)):
            self.assertAlmostEqual(train.learning_rate(cfg, step, updates), target, places=15)
        self.assertEqual((cfg["sigma"], cfg["gamma"], cfg["ema_decay"]), (0.1, 0.1, 0.999))
        model = FlowR2AScore(cfg["model"])
        scene, ego = torch.ones(4, 64, 256), torch.randn(4, 256)
        context, status = model.prepare_condition(scene, ego)
        self.assertEqual(context.shape, (4, 65, 256))
        torch.testing.assert_close(context[:, -1], ego)
        self.assertIs(status, ego)
        masked, shifted = train.augment_conditions(
            scene, ego, {**cfg, "scene_noise": 0.0, "scene_token_dropout": 0.5}
        )
        self.assertTrue(torch.equal(masked[:, :, :1].expand_as(masked), masked))
        self.assertEqual(set(masked.unique().tolist()), {0.0, 1.0})
        self.assertTrue((scene == 1.0).all())
        self.assertFalse(torch.equal(shifted, ego))
        perturbed, _ = train.augment_conditions(scene, ego, {**cfg, "scene_token_dropout": 1.0})
        self.assertAlmostEqual(perturbed.std().item(), 0.03, places=3)

    def test_exact_resume_and_final_refinement(self):
        full, run = self.root / "full", self.root / "resume"
        tiny_train(full)
        step = train.run_training_epoch

        def interrupted(*args):
            if args[-2] == 1:
                raise RuntimeError("simulated interruption")
            return step(*args)

        failure = self.assertRaisesRegex(RuntimeError, "interruption")
        with patch.object(train, "run_training_epoch", side_effect=interrupted), failure:
            tiny_train(run)
        self.assertEqual(load_tensor(run / "last.pt")["step"], 2)
        with self.assertRaisesRegex(RuntimeError, "Resume rejected"):
            tiny_train(run, resume=True, cfg={**tiny_config(), "sigma": 0.12})
        tiny_train(run, resume=True)
        expected, actual = [load_tensor(d / "last.pt") for d in (full, run)]
        self.assertEqual(actual["history"], expected["history"])
        self.assertEqual(actual["step"], 6)
        for kind in ("raw", "ema"):
            for name, tensor in expected[kind].items():
                torch.testing.assert_close(actual[kind][name], tensor, atol=0, rtol=0)
        path = run / "final_ema.pt"
        self.assertEqual(file_hash(path), read_json(run / "TRAINING_COMPLETE.json")["final_ema_sha256"])
        refiner = FlowR2ARefiner.from_checkpoint(path, "cpu")
        refiner.require_conditioner(IDENTITY)
        with self.assertRaises(ValueError):
            refiner.require_conditioner({"condition": "wrong"})
        self.assertEqual((refiner.epoch, refiner.weight_kind), (3, "ema"))
        poses = np.full((8, 3), 3.8, np.float64)
        np.testing.assert_array_equal(refiner.refine(poses, None, None, k=0), poses)
        row = TinyData("val")[0]
        args = (poses, row["scene"].numpy(), row["ego"].numpy())
        adjusted = refiner.refine(*args)
        self.assertEqual(adjusted.dtype, poses.dtype)
        self.assertTrue(np.isfinite(adjusted).all())
        self.assertTrue((np.abs(adjusted[:, 2]) <= np.pi).all())
        np.testing.assert_array_equal(adjusted, refiner.refine(*args, k=20))
        self.assertFalse(np.array_equal(adjusted[:, :2], poses[:, :2]))

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo unavailable")
    def test_ddp_uneven_validation(self):
        try:
            mp.spawn(train_rank, args=(self.root,), nprocs=2, join=True)
        except mp.ProcessRaisedException as exc:
            if "gloo/transport/tcp/device.cc:" in str(exc) and "Operation not permitted" in str(exc):
                self.skipTest("Host prohibits loopback sockets for Gloo")
            raise
        run = self.root / "distributed"
        self.assertEqual(read_json(run / "run.json")["gradient_accumulation"], 2)
        self.assertEqual(read_json(run / "TRAINING_COMPLETE.json")["step"], 6)
        self.assertEqual(len(load_tensor(run / "last.pt")["rng_by_rank"]), 2)
