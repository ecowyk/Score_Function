"""Synthetic on-disk Hydra, first-frame audit and paired parquet archives."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from omegaconf import OmegaConf

from score_function.utils.planner_utils import planner_identity
from scripts.ablation_1214 import protocol as p
from scripts.ablation_1214.report import METRICS
from scripts.friday_relay_1211 import relay


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for obj, attr, name in (
            (relay, "OUT", "friday"), (relay, "ROOT", "."),
            (p, "CONFIG", "score.json"), (p, "WEIGHTS", "score.pt"), (p, "INPUTS", "inputs.json"),
        ):
            mock = patch.object(obj, attr, self.root / name)
            mock.start()
            self.addCleanup(mock.stop)
        self.raw = p.read(relay.REPO / "configs/score_function.json")
        self.raw["paths"].update(root=str(self.root), planner_dir="dp",
                                 planner_args="args.json", planner_checkpoint="dp.pt")
        self.raw.update(reference_seed=p.SEED)
        self.raw["training"].update(batch_size=4096, lr_schedule="cosine_decay", sigma=.1,
                                    init_from_checkpoint=str(relay.B4096_SRC / "last.pt"))
        relay.atomic_json(p.CONFIG, self.raw)
        relay.atomic_json(p.INPUTS, {})
        self.flow = (self.root / "flow.yaml", self.root / "flow.pt")
        for name in (*self.flow, p.WEIGHTS, self.root / "args.json",
                     self.root / "dp.pt", self.root / "dp/diffusion_planner/model.py"):
            name.parent.mkdir(parents=True, exist_ok=True)
            name.write_bytes(b"synthetic")
        self.identity = planner_identity(self.raw)
        self.keys = [("a", "1111"), ("b", "2222")]

    def cell(self, family="dp"):
        ref = self.root / family / "native"
        if family == "dp":
            native = ()
            planner = dict(_target_=relay.DP_TARGET, score_config=str(p.CONFIG), steps=0,
                           reference_seed=None, future_trajectory_sampling={"num_poses": 80})
        else:
            native = self.flow
            planner = dict(_target_="flow_score_cfg18.planner.FlowScorePlanner", steps=0,
                           cfg_weight=1.8, evaluation_seed=p.SEED, config_path=str(native[0]),
                           checkpoint_path=str(native[1]))
        cfg = dict(output_dir=str(ref), planner={"archived": planner},
                   seed=13 if family == "dp" else p.SEED, scenario_builder={},
                   scenario_filter={"shuffle": True, "num_scenarios_per_type": 20},
                   number_of_gpus_allocated_per_simulation=0.125,
                   ego_controller={"_target_": "test.TrackingController"},
                   observation={"_target_": "test.TracksObservation"},
                   metric_aggregator={"test": {"challenge_name": "closed_loop_nonreactive_agents"}})
        key = f"{family}_hard_NR"
        return p.Cell(key, ref, cfg, self.keys, p.assets.LEDGER[key][0], native,
                      self.root / family / "wsd", 77.)

    def save(self, run, cfg, score=75., keys=None):
        pairs = self.keys if keys is None else keys
        hydra = run / "code/hydra"
        agg = run / "aggregator_metric"
        for directory in (hydra, agg):
            directory.mkdir(exist_ok=True, parents=True)
        OmegaConf.save(OmegaConf.create(cfg), hydra / "config.yaml")
        pd.DataFrame([dict(log_name=a, scenario_name=b, succeeded=True) for a, b in pairs]
                     ).to_parquet(run / "runner_report.parquet")
        records = [dict(log_name=a, scenario=b, score=score / 100,
                        **{m: 0.5 for m in METRICS.values()}) for a, b in reversed(pairs)]
        records.append(dict(log_name=None, scenario="final_score", score=score / 100,
                            num_scenarios=len(pairs)))
        pd.DataFrame(records).to_parquet(agg / "score.parquet")
        (agg / "other_SMOKE.parquet").touch()

    def audits(self, run, vmin):
        audit = dict(epoch=150, weight_kind="ema", K=20, gamma=0.1, sigma_score=0.1, finite=True,
                     native_pose_count=80, score_pose_count=80, evaluation_seed=p.SEED,
                     seed_policy="once_per_scenario_before_native_initialization",
                     cfg_weight=1.8, effective_cfg_weight=1.8, use_cfg=True,
                     near_horizon_ramp_steps=0, near_horizon_ramp_mode="linear",
                     min_progress_ratio=0, speed_gate_mode="all", speed_horizon_steps=10,
                     min_speed_mps=vmin)
        for i, speed in enumerate((0.8, 3.0)):
            relay.atomic_json(run / f"refinement_audit/{i}.json", dict(
                audit, initial_planned_speed_mps=[speed] if vmin else None,
                speed_gated=speed < vmin, completed_steps=0 if speed < vmin else 20))

    def test_both_families_with_all_thresholds_preserve_cohort(self):
        for family in ("dp", "flow"):
            cell = self.cell(family)
            original = copy.deepcopy(cell.base)
            for vmin in (0., 1.5, 2., 3.):
                run = self.root / f"{family}_{vmin}"
                cfg = p.build(cell, vmin, "ours", run, 4)
                wrapper = p.planner(cfg)
                self.assertFalse(cfg["scenario_filter"]["shuffle"])
                self.assertIsNone(cfg["scenario_filter"]["num_scenarios_per_type"])
                self.assertEqual(cfg["scenario_filter"]["scenario_tokens"], ["1111", "2222"])
                self.assertEqual(cfg["scenario_filter"]["log_names"], ["a", "b"])
                if family == "dp":
                    self.assertEqual((cfg["seed"], wrapper["reference_seed"]), (13, 20260922))
                    self.assertEqual(wrapper["_target_"], p.DP_TARGET)
                    self.assertIsNone(wrapper["trace_dir"])
                else:
                    self.assertEqual((cfg["seed"], wrapper["evaluation_seed"]), (20260922, 20260922))
                    self.assertEqual(wrapper["cfg_weight"], 1.8)
                    self.assertEqual(wrapper["_target_"], p.FLOW_TARGET)
                    self.audits(run, vmin)
                self.assertEqual(wrapper["score_checkpoint"], str(p.WEIGHTS))
                self.assertEqual(wrapper["frame_dir"], str(run / "frames"))
                for field, value in dict(relay.EVAL_PARAMS, min_speed_mps=vmin).items():
                    self.assertEqual(wrapper[field], value)
                self.save(run, cfg)
                self.assertEqual(p.validate(cell, vmin, "ours", run, 8), 75.)
            self.assertEqual(cell.base, original)
            self.assertFalse(cell.ref.exists())

    def test_native_variant_controls_and_no_cross_writes(self):
        cell, run = self.cell(), self.root / "native"
        for variant in ("ours", "k0", "dp_native_joint", "dp_native_frozen_nbr"):
            cfg = p.build(cell, 1.5, variant, run, 4, paired_check=True)
            wrapper = p.planner(cfg)
            self.assertEqual(wrapper["variant"], variant)
            self.assertTrue(wrapper["paired_check"])
            self.assertEqual(wrapper["steps"], 0 if variant == "k0" else 20)
            self.assertEqual(wrapper["min_speed_mps"], 0.0 if variant == "k0" else 1.5)
            self.assertEqual(wrapper["reference_seed"], 20260922)
            self.assertTrue(wrapper["heading_projection"])
            self.assertEqual(wrapper["speed_gate_mode"], "all")
            wrapper["frame_dir"] = str(cell.ref)
            with self.assertRaisesRegex(ValueError, "frame_dir"):
                p.output_paths_safe(cfg, run)
        for bad in (float("inf"), float("nan"), -1, True):
            with self.assertRaises(ValueError):
                p.build(cell, bad, "ours", run, 4)
        with self.assertRaises(ValueError):
            p.build(self.cell("flow"), 1.5, "dp_native_joint", run, 4)

    def test_read_only_friday_v15_verification(self):
        with patch.dict(p.assets.COHORTS, hard=2):
            for family in ("dp", "flow"):
                cell = self.cell(family)
                self.save(cell.ref, cell.base, cell.k0)
                row = dict(k0=str(cell.ref), k0_score=cell.k0, all="/unused")
                cfg = p._build(cell, 1.5, "ours", cell.wsd, 8, False, archived=True)
                self.assertNotIn("frame_dir", p.planner(cfg))
                if family == "flow":
                    self.audits(cell.wsd, 1.5)
                self.save(cell.wsd, cfg, cell.wsd_score)
                path = relay.OUT / "eval" / p.TASK / cell.key / "done.json"
                hashes = p.fingerprints()
                doc = dict(state="complete", task=p.TASK, key=cell.key, epoch=150, n=2,
                           fingerprints=hashes, k0=str(cell.ref), k0_score=cell.k0,
                           score=cell.wsd_score, run=str(cell.wsd))
                relay.atomic_json(path, doc)
                before = {r: r.read_bytes() for r in self.root.rglob("*") if r.is_file()}
                anchor = p.reference(cell.key, row, self.identity, hashes)
                self.assertEqual(before, {r: r.read_bytes() for r in self.root.rglob("*") if r.is_file()})
                self.assertEqual((anchor.keys, anchor.wsd_score), (cell.keys, cell.wsd_score))
                for changes in (dict(score=78.), dict(epoch=1058), dict(fingerprints={})):
                    relay.atomic_json(path, dict(doc, **changes))
                    with self.assertRaises(ValueError):
                        p.reference(cell.key, row, self.identity, hashes)
                relay.atomic_json(path, doc)
                p.planner(cell.base)["reference_seed" if family == "dp" else "evaluation_seed"] = p.SEED + 1
                self.save(cell.ref, cell.base, cell.k0)
                with self.assertRaises(ValueError):
                    p.reference(cell.key, row, self.identity, hashes)

    def test_reuse_rejects_config_drift_mismatched_cohort_and_invalid_audit(self):
        cell, run = self.cell("flow"), self.root / "test"
        cfg = p.build(cell, 3., "ours", run, 8)
        self.save(run, cfg)
        self.audits(run, 3.)
        with self.assertRaisesRegex(ValueError, "settings changed"):
            p.validate(cell, 0., "ours", run, 8)
        self.audits(run, 1.5)
        with self.assertRaisesRegex(ValueError, "min_speed_mps"):
            p.validate(cell, 3., "ours", run, 8)
        self.save(run, cfg, keys=[("a", "1111"), ("b", "3333")])
        with self.assertRaisesRegex(ValueError, "cohort"):
            p.validate(cell, 3., "ours", run, 8)

    def test_wsd_epoch_and_frozen_planner_are_required(self):
        state = dict(config=self.raw, weight_kind="ema", epoch=150, step=34650, sigma_score=.1,
                     criterion="final_epoch_ema_export", planner=self.identity)
        with patch("score_function.utils.checkpoint.load_selected", return_value=(None, state)):
            self.assertEqual(p.weights(), self.identity)
            for change in (dict(epoch=1058), dict(planner={}), dict(step=244398), dict(weight_kind="raw")):
                with patch.dict(state, change), self.assertRaises(ValueError):
                    p.weights()
