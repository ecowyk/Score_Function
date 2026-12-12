"""Deep Task 3 planning, transition and evaluation without any nuPlan data."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_training_pipeline import fixture

from score_function.train import train
from score_function.utils.config import load_config
from score_function.utils.dataset import EpochBatchSampler
from score_function.utils.train_utils import load_tensor
from score_function.utils.training_budget import learning_rate_at_step, training_budget
from scripts.friday_relay_1211 import preflight, relay


class DeepRelayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        src = self.root / "reference/score"
        for obj, name, value in (
            (relay, "B2048_SRC", src), (relay, "TRAIN_OUT_ROOT", self.root / "runs"),
            (relay, "OUT", self.root / "results"), (preflight, "ROOT", self.root),
        ):
            p = patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.specs = {s["name"]: s for s in relay.prepare_task_specs(8)}
        self.task = self.specs[relay.DEEP_WSD]
        self.main = self.task["main_stage"]
        cfg = load_config(relay.REPO / "configs/score_function.json", self.root)
        cfg["output"] = cfg["paths"]["run_dir"] = str(src.parent)
        cfg["training"].update(microbatch_size=256, sigma=0.1)
        cfg["model"]["temporal_attention"] = True
        self.cfg = cfg
        relay.atomic_json(src / "config.json", cfg)
        relay.atomic_json(src / "model_info.json", dict(
            train_samples=947912, world_size=8, global_batch=2048, microbatch_per_rank=256,
            gradient_accumulation=1, updates_per_epoch=462,
            training_budget=training_budget(cfg["training"], 947912),
        ))
        relay.atomic_json(src / "status.json", dict(state="complete", epoch=529, step=244398))
        relay.atomic_json(src / "provenance.json", dict(cache_sha256="fixture"))

    def test_dry_preflight_no_main_checkpoint_or_writes(self):
        with patch.object(preflight, "verify_training_cache") as check:
            preflight.check_deep_chain(self.task)
            check.assert_called_once()
        self.assertFalse(relay.TRAIN_OUT_ROOT.exists())
        with self.assertRaises(FileNotFoundError):
            relay.build_train_config(self.task)
        relay.atomic_json(self.main["run_root"] / "train_config.json", {})
        with patch.object(preflight, "verify_training_cache"), self.assertRaisesRegex(
                ValueError, "Conflicting"):
            preflight.check_deep_chain(self.task)

    def test_budgets_architecture_and_source(self):
        main = load_config(relay.build_train_config(self.main), self.root)
        self.assertFalse(main["training"].get("init_from_checkpoint"))
        for k, value in relay.DEEP_MODEL.items():
            self.assertEqual(main["model"][k], value)
        score = self.task["src_score"]
        relay.atomic_json(score / "config.json", main)
        (score / "last.pt").touch()
        wsd = load_config(relay.build_train_config(self.task), self.root)
        self.assertEqual(wsd["training"]["init_from_checkpoint"], str(score / "last.pt"))
        self.assertEqual(wsd["training"]["seed"], main["training"]["seed"] + 1000)
        self.assertEqual(main["model"], wsd["model"])
        for cfg, spec, epochs, steps in ((main, self.main, 1058, 244398), (wsd, self.task, 150, 34650)):
            tr = cfg["training"]
            self.assertEqual((tr["sigma"], tr["batch_size"], tr["microbatch_size"]), (0.1, 4096, 512))
            budget = training_budget(tr, 947912)
            self.assertEqual((budget["planned_epochs"], budget["planned_optimizer_updates"]), (epochs, steps))
            state = dict(config=cfg, epoch=epochs, step=steps, sigma_score=0.1)
            relay.check_deep_checkpoint(spec, state, cfg)
            for change in (dict(epoch=75), dict(step=steps - 1), dict(sigma_score=0.05)):
                with self.assertRaises(ValueError):
                    relay.check_deep_checkpoint(spec, dict(state, **change), cfg)
        for step in (0, 231, 462, 1847, 1848, 244397):
            self.assertEqual(learning_rate_at_step(main["training"], step, 231, 0),
                             learning_rate_at_step(self.cfg["training"], step, 462, 0))
        self.assertAlmostEqual(learning_rate_at_step(wsd["training"], 34649, 231, 0), 1e-5)
        for section, key, value in (("model", "num_blocks", 1), ("training", "init_from_checkpoint", "other")):
            wrong = copy.deepcopy(wsd)
            wrong[section][key] = value
            with self.assertRaises(ValueError):
                relay.check_deep_checkpoint(self.task, dict(state, config=wrong), wrong)
        self.assertEqual(relay.read_json(relay.B2048_SRC / "config.json"), self.cfg)

    def test_both_stages_match_original_b4096_one_microbatch_per_rank(self):
        cfg = self.cfg
        for spec in (self.main, self.task):
            cfg = relay.stage_config(spec, cfg)
            tr = cfg["training"]
            self.assertEqual(tr["microbatch_size"], self.specs["b4096_wsd"]["microbatch_size"])
            shards = []
            for rank in range(8):
                sampler = EpochBatchSampler(4096, tr["batch_size"], tr["microbatch_size"], rank, 8)
                self.assertEqual(len(sampler), 1)
                batch, = sampler
                self.assertEqual(len(batch), 512)
                shards.extend(batch)
            self.assertEqual(sorted(shards), list(range(4096)))
            wrong = copy.deepcopy(cfg)
            wrong["training"]["microbatch_size"] = 256
            with self.assertRaises(ValueError):
                relay.check_deep_config(spec, wrong)

    def test_only_wsd_is_evaluated_and_main_failure_blocks_transition(self):
        ids = list("01234567")
        mask = ",".join(ids)
        with patch.object(relay, "run_training", side_effect=[("main", "early"), ("wsd", "ema"),
                                                            RuntimeError("failed")]) as run, \
                patch.object(relay, "write_summary"), patch.object(relay, "run_eval_cells") as evaluate:
            relay.run_task(self.task, mask, ids, None)
            self.assertEqual([c.args[0] for c in run.call_args_list], [self.main, self.task])
            evaluate.assert_called_once_with(self.task, "wsd", "ema", ids, None)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                relay.run_task(self.task, mask, ids, None)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(len(set(relay.EVAL_CELLS)), 12)
        self.assertTrue(all("_val_" not in k for k in relay.EVAL_CELLS[:8]))

    def test_legacy_is_explicit_and_does_not_share_outputs(self):
        self.assertEqual(relay.selected_tasks(relay.DEFAULT_TASKS), {"b4096_wsd", "b2048_wsd", relay.DEEP_WSD})
        for selected, n in (({relay.DEEP_WSD}, 4), ({relay.LEGACY_DEEP, relay.DEEP_WSD}, 8)):
            with self.assertRaises(ValueError):
                relay.validate_selection(selected, n)
        old = self.specs[relay.LEGACY_DEEP]
        self.assertEqual(relay.stage_config(old, self.cfg)["training"], self.cfg["training"])
        self.assertEqual(len({s["run_root"] for s in (old, self.task, self.main)}), 3)

    def test_summary_does_not_mix_old_receipts(self):
        relay.atomic_json(relay.OUT / "inputs.json", {
            k: dict(k0_score=70, old_score=72, all_score=73) for k in relay.EVAL_CELLS
        })
        old = self.specs[relay.LEGACY_DEEP]["run_root"]
        relay.atomic_json(old / "score/status.json", dict(state="running"))
        relay.atomic_json(old / "backup_1212/stopped.json", dict(step=13860))
        for task, delta in (("b4096_wsd", 1), (relay.DEEP_WSD, 4)):
            relay.atomic_json(relay.OUT / "eval" / task / "dp_val_NR/done.json",
                              dict(score=70 + delta, delta_vs_k0=delta))
        relay.write_summary()
        text = (relay.OUT / "SUMMARY.md").read_text()
        self.assertIn("paused (step 13860)", text)
        self.assertIn("**71.0000** (+1.00) | — | — | **74.0000** (+4.00)", text)
        self.assertIn(self.main["name"], text)

    def test_small_cpu_train_wsd_resume_ema_and_adam_steps(self):
        # Tiny data and width, real four-block training, AdamW, EMA, export and resume.
        cfg, _ = fixture(self.root / "synthetic")
        cfg["model"].update(num_blocks=4, temporal_attention=True)
        cfg["training"].update(sigma=0.1, microbatch_size=2, early_stopping=False,
                               lr_schedule="constant_after_warmup")
        cfg["output"] = str(self.main["run_root"])
        train(cfg, device_override="cpu")
        score = self.task["src_score"]
        main = load_tensor(score / "last.pt")
        self.assertTrue(main["finished"])
        spec = dict(self.task, expected_epoch=2, batch_size=4, microbatch_size=2, validate_every=1)
        wsd = relay.stage_config(spec, main["config"])
        train(wsd, device_override="cpu", stop_after_updates=1)
        train(wsd, device_override="cpu", resume=True)
        out = spec["run_root"] / "score"
        last = load_tensor(out / "last.pt")
        self.assertEqual(last["step"], 4)
        self.assertEqual(int(last["optimizer"]["state"][0]["step"]), 8)
        self.assertAlmostEqual(last["history"][-1]["lr"], 1e-5)
        ema = load_tensor(relay.export_final_ema(out))
        self.assertTrue(all(torch.equal(ema["score_branch"][k], v) for k, v in last["ema_branch"].items()))
        self.assertEqual(ema["weight_kind"], "ema")
        self.assertEqual(relay.export_final_ema(out), out / "final_ema.pt")
