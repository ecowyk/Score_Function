"""CPU regression tests for native 4 s DSM and the original 8 s protocol."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from score_function.model.score_branch import build_model
from score_function.train_epoch import train_epoch, validate_epoch
from score_function.utils.config import load_config
from score_function.utils.train_utils import sample_noise


BASE = Path(__file__).resolve().parents[1] / "configs/score_function.json"


class Probe(torch.nn.Module):
    """A differentiable score with a closed-form DSM loss."""

    def __init__(self, horizon):
        super().__init__()
        self.future_len = horizon
        self.scale = torch.nn.Parameter(torch.tensor(0.5))
        self.inputs = []

    def forward(self, noisy, context, route):
        self.inputs.append(noisy.detach().clone())
        return self.scale * noisy


class NativeDSMTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(BASE.read_text())
        self.cfg["model"].update(temporal_attention=True, neighbor_future=False)
        self.tr = self.cfg["training"]
        self.tr.update(sigma=0.1, num_workers=0, microbatch_size=2, validation_repeats=1)
        self.clean = torch.arange(3 * 80 * 4, dtype=torch.float32).reshape(3, 80, 4) / 1000

    def config(self, horizon):
        self.cfg["model"]["future_len"] = horizon
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(self.cfg))
            return load_config(path)

    def test_native_position_table_and_strict_weights(self):
        short = build_model(self.config(40), "cpu")
        full = build_model(self.config(80), "cpu")
        self.assertEqual(short.temporal_pos.shape, (1, 40, 192))
        self.assertEqual(full.temporal_pos.shape, (1, 80, 192))
        with self.assertRaisesRegex(RuntimeError, "temporal_pos"):
            short.load_state_dict(full.state_dict(), strict=True)
        with self.assertRaises(ValueError):
            self.config(41)

    def test_neighbor_cache_only_supported_at_original_horizon(self):
        self.cfg["model"]["neighbor_future"] = True
        self.cfg["paths"]["neighbor_cache"] = "neighbors/index.json"
        self.cfg["data"]["neighbor_batch_size"] = 16
        self.config(80)
        with self.assertRaises(ValueError):
            self.config(40)

    def train_once(self, horizon, clean):
        model, ema = Probe(horizon), Probe(horizon)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        # Online training supplies raw records without a target until augmentation.
        raw = {"raw_ego_agent_future": clean[..., :3], "tokens": ["a", "b"]}

        def augment(batch):
            self.assertEqual(batch["raw_ego_agent_future"].shape, (2, 80, 3))
            self.assertFalse(torch.is_grad_enabled())
            return dict(target=clean + 1, context=torch.zeros(2, 107, 192), route=torch.zeros(2, 192))

        eps = torch.linspace(-1, 1, 2 * horizon * 4).reshape(2, horizon, 4)
        with patch("torch.randn_like", return_value=eps) as draw:
            step, = train_epoch(
                [raw], model, optimizer, self.tr, ema, "cpu", start_step=0, start_update=0,
                updates_per_epoch=1, accumulation=1, next_lr=0.01, batch_transform=augment,
            )
        target = clean[:, :horizon] + 1
        draw.assert_called_once()
        torch.testing.assert_close(draw.call_args.args[0], target)
        noisy = target + 0.1 * eps
        torch.testing.assert_close(model.inputs[0], noisy)
        expected = (0.1 * (0.5 * noisy) + eps).square().mean().item()
        self.assertAlmostEqual(step["train_dsm"], expected, places=6)
        self.assertEqual(step["sample_presentations"], 2)
        self.assertNotEqual(model.scale.item(), 0.5)
        return step["train_dsm"], model.scale.item()

    def test_train_augments_before_crop_and_ignores_tail(self):
        clean = self.clean[:2]
        changed = clean.clone()
        changed[:, 40:] += 100
        self.assertEqual(self.train_once(40, clean), self.train_once(40, changed))
        self.assertNotEqual(self.train_once(80, clean), self.train_once(80, changed))

    def validate_once(self, horizon, clean):
        tokens = ["a", "b", "c"]  # Partial final batch must be weighted by element count.
        rows = [dict(target=y, context=torch.zeros(107, 192), route=torch.zeros(192),
                     record={"token": token}) for y, token in zip(clean, tokens)]
        models = {"raw": Probe(horizon), "ema": Probe(horizon)}
        losses = validate_epoch(models, rows, self.tr, "cpu")
        eps = sample_noise((horizon, 4), tokens, self.tr["validation_seed"], "clean_validation_0")
        noisy = clean[:, :horizon] + 0.1 * eps
        expected = (0.1 * (0.5 * noisy) + eps).square().double().mean().item()
        for name, model in models.items():
            torch.testing.assert_close(torch.cat(model.inputs), noisy)
            self.assertAlmostEqual(losses[name], expected, places=7)
        return losses

    def test_validation_uses_matching_noise_and_loss_denominator(self):
        changed = self.clean.clone()
        changed[:, 40:] -= 100
        self.assertEqual(self.validate_once(40, self.clean), self.validate_once(40, changed))
        self.assertNotEqual(self.validate_once(80, self.clean), self.validate_once(80, changed))



class ShortPipeline(unittest.TestCase):
    def test_actual_small_main_resume_cosine_and_reload(self):
        import copy
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_training_pipeline import fixture
        from score_function.train import train
        from score_function.utils.train_utils import load_tensor, file_hash
        from scripts.flowdrive_dsm4s.launch import final_ema, MAIN, WSD
        from scripts.flowdrive_matrix.fd_horizon import check_horizon
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = fixture(tmp)
            cfg["model"].update(future_len=40, temporal_attention=True, hidden_dim=192, num_heads=6)
            cfg["training"].update(batch_size=4, microbatch_size=4, early_stopping=False, sigma=0.1,
                                   max_epochs=1, minimum_epochs=1, lr_schedule="constant_after_warmup")
            cfg["paths"]["run_dir"] = cfg["output"] = str(Path(tmp) / MAIN)
            train(cfg, stop_after_updates=1)
            train(cfg, resume=True)
            score = Path(cfg["output"]) / "score"
            digest = file_hash(cfg["cache"])
            final_ema(score, cfg, digest, world=1, samples=8)
            main = load_tensor(score / "last.pt")
            cool = copy.deepcopy(cfg)
            cool["paths"]["run_dir"] = cool["output"] = str(Path(tmp) / WSD)
            cool["training"].update(lr_schedule="cosine_decay", min_learning_rate=1e-5,
                                    init_from_checkpoint=str(score / "last.pt"),
                                    seed=cfg["training"]["seed"] + 1000)
            train(cool)
            dest = Path(cool["output"]) / "score"
            state = load_tensor(dest / "last.pt")
            self.assertEqual(state["optimizer"]["state"][0]["step"].item(),
                             main["optimizer"]["state"][0]["step"].item() + 2)
            self.assertEqual(state["step"], 2)
            exported = load_tensor(final_ema(dest, cool, digest, world=1, samples=8))
            model = build_model(cool, "cpu")
            model.load_state_dict(exported["score_branch"], strict=True)
            check_horizon(cool, exported, model, True)
            for k, v in state["ema_branch"].items():
                self.assertTrue(torch.equal(v, model.state_dict()[k]))
            with self.assertRaises(ValueError):
                check_horizon(cool, exported, model, False)


if __name__ == "__main__":
    unittest.main()
