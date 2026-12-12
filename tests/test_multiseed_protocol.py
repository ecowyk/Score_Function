"""Paired nuPlan seed contracts on tiny, real Hydra + Parquet archives."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from omegaconf import OmegaConf

from score_function.utils.planner_utils import planner_identity
from scripts.friday_relay_1211 import relay
from scripts.multiseed_1212 import protocol as p


class MultiSeedProtocolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for obj, attr, filename in (
            (relay, "OUT", "friday"), (relay, "ROOT", "."), (p, "OLD", "legacy/jobs"),
            (p, "CONFIG", "score.json"), (p, "WEIGHTS", "score.pt"), (p, "INPUTS", "inputs.json"),
        ):
            mock = patch.object(obj, attr, self.root / filename)
            mock.start()
            self.addCleanup(mock.stop)
        # Use the production config loader and provenance check, but never load a planner.
        self.raw = p.read(relay.REPO / "configs/score_function.json")
        self.raw["paths"].update(root=str(self.root), planner_dir="dp",
                                 planner_args="args.json", planner_checkpoint="dp.pt")
        self.raw["reference_seed"] = p.ANCHOR
        self.raw["refinement"]["steps"] = 0
        relay.atomic_json(p.CONFIG, self.raw)
        relay.atomic_json(p.INPUTS, {})
        self.native = (self.root / "flow.yaml", self.root / "flow.pt")
        for name in (*self.native, p.WEIGHTS, self.root / "args.json",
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
            native = self.native
            planner = dict(_target_="flow_score_cfg18.planner.FlowScorePlanner", steps=0,
                           cfg_weight=1.8, evaluation_seed=p.ANCHOR, config_path=str(native[0]),
                           checkpoint_path=str(native[1]))
        cfg = dict(output_dir=str(ref), planner={"archived": planner},
                   seed=13 if family == "dp" else p.ANCHOR, scenario_builder={},
                   scenario_filter={"shuffle": True, "num_scenarios_per_type": 20},
                   number_of_gpus_allocated_per_simulation=0.125,
                   ego_controller={"_target_": "test.TrackingController"},
                   observation={"_target_": "test.TracksObservation"},
                   metric_aggregator={"test": {"challenge_name": "closed_loop_nonreactive_agents"}})
        return p.Cell(f"{family}_hard_NR", ref, cfg, self.keys, 75.0, native, {})

    def save(self, run, cfg, score=75.0, keys=None):
        pairs = self.keys if keys is None else keys
        hydra = run / "code/hydra"
        agg = run / "aggregator_metric"
        for directory in (hydra, agg):
            directory.mkdir(exist_ok=True, parents=True)
        OmegaConf.save(OmegaConf.create(cfg), hydra / "config.yaml")
        pd.DataFrame([dict(log_name=a, scenario_name=b, succeeded=True) for a, b in pairs]
                     ).to_parquet(run / "runner_report.parquet")
        records = [dict(log_name=a, scenario=b, score=score / 100) for a, b in reversed(pairs)]
        records.append(dict(log_name=None, scenario="final_score", score=score / 100,
                            num_scenarios=len(pairs)))
        pd.DataFrame(records).to_parquet(agg / "score.parquet")

    def test_both_arms_frozen_cohort_and_effective_seeds(self):
        for family in ("dp", "flow"):
            cell = self.cell(family)
            original = copy.deepcopy(cell.base)
            for seed in p.SEEDS:
                for k in (0, 20):
                    cfg = p.build(cell, seed, k, self.root / f"{family}_{seed}_{k}", 4)
                    wrapper = p.planner(cfg)
                    self.assertEqual(wrapper["steps"], k)
                    self.assertFalse(cfg["scenario_filter"]["shuffle"])
                    self.assertIsNone(cfg["scenario_filter"]["num_scenarios_per_type"])
                    self.assertEqual(cfg["scenario_filter"]["scenario_tokens"], ["1111", "2222"])
                    self.assertEqual(cfg["scenario_filter"]["log_names"], ["a", "b"])
                    if family == "dp":
                        self.assertEqual((cfg["seed"], wrapper["reference_seed"]), (13, seed))
                    else:
                        self.assertEqual((cfg["seed"], wrapper["evaluation_seed"]), (seed, seed))
                        self.assertEqual(wrapper["cfg_weight"], 1.8)
                        self.assertEqual(wrapper["_target_"], p.flow.flow_queue.PLANNER_TARGET)
                    if family == "dp" or k:
                        self.assertEqual(wrapper["score_checkpoint"], str(p.WEIGHTS))
                    if k:
                        for field, value in relay.EVAL_PARAMS.items():
                            self.assertEqual(wrapper[field], value)
            self.assertEqual(cell.base, original)

    def test_read_reference_checks_ledger_and_seed(self):
        with patch.dict(p.assets.COHORTS, hard=2):
            for family in ("dp", "flow"):
                cell = self.cell(family)
                score = p.assets.LEDGER[cell.key][0]
                self.save(cell.ref, cell.base, score)
                row = dict(k0=str(cell.ref), k0_score=score, all=str(cell.ref))
                anchor = p.reference(cell.key, row, self.identity)
                self.assertEqual(anchor.keys, self.keys)
                self.assertEqual(p.archived(anchor, p.ANCHOR, 0, self.identity, {}, 8),
                                 (cell.ref, anchor.k0))
                field = "reference_seed" if family == "dp" else "evaluation_seed"
                p.planner(cell.base)[field] = p.ANCHOR + 1
                self.save(cell.ref, cell.base, score)
                with self.assertRaises(ValueError):
                    p.reference(cell.key, row, self.identity)

    def test_legacy_dp_k0_effective_seed_and_sampling(self):
        cell = self.cell()
        seed = p.SEEDS[0]
        run = self.root / "legacy/run"
        cfg = copy.deepcopy(cell.base)
        cfg["output_dir"] = str(run)
        old = self.root / "legacy.json"
        relay.atomic_json(old, dict(self.raw, reference_seed=seed))
        p.planner(cfg)["score_config"] = str(old)
        label = f"hard_NR_seed{seed}_K0"
        receipt = dict(state="complete", id=label, setting="hard_NR", seed=seed, K=0,
                       result_dir=str(run), scenario_keys=self.keys, metrics={"score": 0.75})
        relay.atomic_json(p.OLD / f"{label}.json", receipt)
        self.save(run, cfg)
        self.assertEqual(p.archived(cell, seed, 0, self.identity, {}, 8), (run, 75.0))
        self.assertIsNone(p.archived(cell, seed, 20, self.identity, {}, 8))
        for changes in (dict(reference_seed=p.ANCHOR), dict(steps=20),
                        dict(future_trajectory_sampling={"num_poses": 79})):
            bad = copy.deepcopy(cfg)
            p.planner(bad).update(changes)
            self.save(run, bad)
            with self.assertRaises(ValueError):
                p.archived(cell, seed, 0, self.identity, {}, 8)

    def test_friday_reuse_and_reject_wrong_checkpoint_or_score(self):
        cell = self.cell()
        run = self.root / "friday/k20"
        self.save(run, p.build(cell, p.ANCHOR, 20, run, 8), 77)
        path = relay.OUT / "eval" / p.TASK / cell.key / "done.json"
        doc = dict(state="complete", task=p.TASK, key=cell.key, epoch=150, n=2,
                   fingerprints=p.fingerprints(), k0=str(cell.ref), k0_score=75.0,
                   score=77.0, run=str(run))
        relay.atomic_json(path, doc)
        self.assertEqual(p.archived(cell, p.ANCHOR, 20, self.identity, p.fingerprints(), 4),
                         (run, 77.0))
        for changes in (dict(fingerprints={}), dict(score=78), dict(k0=str(run)), dict(epoch=1058)):
            relay.atomic_json(path, dict(doc, **changes))
            with self.assertRaises(ValueError):
                p.archived(cell, p.ANCHOR, 20, self.identity, p.fingerprints(), 4)

    def test_validator_rejects_wrong_seed_config_and_same_size_different_cohort(self):
        for family in ("dp", "flow"):
            cell = self.cell(family)
            run = self.root / f"{family}_k0"
            cfg = p.build(cell, p.SEEDS[0], 0, run, 8)
            self.save(run, cfg)
            self.assertEqual(p.validate(cell, p.SEEDS[0], 0, run, 8), 75)
            with self.assertRaises(ValueError):
                p.validate(cell, p.SEEDS[1], 0, run, 8)
            with self.assertRaises(ValueError):
                p.validate(cell, p.SEEDS[0], 20, run, 8)
            self.save(run, cfg, keys=[("a", "1111"), ("b", "3333")])
            with self.assertRaises(ValueError):
                p.validate(cell, p.SEEDS[0], 0, run, 8)

    def test_flow_k20_requires_matching_seed_and_threshold_audits(self):
        cell = self.cell("flow")
        seed = p.SEEDS[-1]
        run = self.root / "flow_k20"
        self.save(run, p.build(cell, seed, 20, run, 8), score=76.0)
        folder = run / "refinement_audit"
        audit = dict(epoch=150, weight_kind="ema", K=20, gamma=0.1, sigma_score=0.1, finite=True,
                     native_pose_count=80, score_pose_count=80, evaluation_seed=seed,
                     seed_policy="once_per_scenario_before_native_initialization",
                     cfg_weight=1.8, effective_cfg_weight=1.8, use_cfg=True,
                     near_horizon_ramp_steps=0, near_horizon_ramp_mode="linear",
                     min_progress_ratio=0, speed_gate_mode="all", speed_horizon_steps=10,
                     min_speed_mps=1.5, initial_planned_speed_mps=[1.5],
                     speed_gated=False, completed_steps=20)
        relay.atomic_json(folder / "a.json", dict(audit, initial_planned_speed_mps=[0.8],
                                                  speed_gated=True, completed_steps=0))
        relay.atomic_json(folder / "b.json", audit)
        self.assertEqual(p.validate(cell, seed, 20, run, 8), 76)
        for changes in (dict(evaluation_seed=p.ANCHOR), dict(effective_cfg_weight=1.0),
                        dict(completed_steps=0), dict(epoch=1058)):
            relay.atomic_json(folder / "b.json", dict(audit, **changes))
            with self.assertRaises(ValueError):
                p.validate(cell, seed, 20, run, 8)
