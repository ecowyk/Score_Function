import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_flow_reactive_ramp as runner


class FlowPairingTests(unittest.TestCase):
    def test_reference_identity_and_copied_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, copy_path = (Path(tmp) / name for name in ("old", "copy"))
            original.write_bytes(b"Flow")
            copy_path.write_bytes(original.read_bytes())
            for target in (runner.flow_queue.PLANNER_TARGET, "flow_score_cfg18.planner.FlowScorePlanner"):
                ref = dict(_target_=target, steps=0, evaluation_seed=42, cfg_weight=1.8,
                           config_path=str(original), checkpoint_path=str(original))
                def check(ref, seed=42):
                    cfg = {"planner": {"archived_name": ref}, "seed": 42}
                    return runner.validate_reference_k0(cfg, seed, 1.8, copy_path, original)
                self.assertEqual(check(ref), 42)
                for change in (dict(_target_="unrelated.Planner"), dict(steps=20),
                               dict(cfg_weight=1.0), dict(evaluation_seed=43)):
                    with self.assertRaises(ValueError):
                        check({**ref, **change})
                with self.assertRaises(ValueError):
                    check(ref, 99)
            copy_path.write_bytes(b"other Flow asset")
            with self.assertRaises(ValueError):
                check(ref)

    def test_legacy_reuse_compares_missing_mode_as_all(self):
        cfg = dict(planner=dict(flow_score=dict(_target_=runner.flow_queue.PLANNER_TARGET)),
                   scenario_builder={}, scenario_filter={})
        legacy = copy.deepcopy(cfg)
        cfg["planner"]["flow_score"]["speed_gate_mode"] = "all"
        signature = runner.shared.evaluation_signature
        self.assertEqual(signature(legacy), signature(cfg))
        self.assertNotIn("speed_gate_mode", legacy["planner"]["flow_score"])
        cfg["planner"]["flow_score"]["speed_gate_mode"] = "launch_only"
        self.assertNotEqual(signature(legacy), signature(cfg))

    def test_moved_assets_require_evidence_from_the_reference_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = str(root / "missing")
            moved = root / "moved"
            moved.write_bytes(b"frozen_flow")
            reference = root / "hard_R" / "flow_planner" / "native"
            reference.mkdir(parents=True)
            cfg = dict(planner=dict(flow_score=dict(_target_=runner.flow_queue.PLANNER_TARGET,
                       config_path=original, checkpoint_path=original, cfg_weight=1.8)), seed=0)
            def check():
                return runner.validate_reference_k0(cfg, 0, 1.8, moved, moved, reference)
            with self.assertRaises(ValueError):
                check()
            receipt = dict(inputs={original: runner.shared.file_hash(moved)},
                           jobs=[dict(variant="flow_planner", K=0, output=str(reference))])
            (root / "plan.json").write_text(json.dumps(receipt))
            self.assertEqual(check(), 0)
            moved.write_bytes(b"new_model")
            with self.assertRaises(ValueError):
                check()
            (root / "plan.json").unlink()
            raw = root / "flow_planner" / "raw"
            raw.mkdir(parents=True)
            (root / "protocol.json").write_text(json.dumps(dict(variant="flow_planner",
                flow_commit=runner.flow_queue.FLOW_COMMIT, hashes=receipt["inputs"])))
            moved.write_bytes(b"frozen_flow")
            self.assertEqual(runner.validate_reference_k0(cfg, 0, 1.8, moved, moved, raw), 0)

    def test_gate_audits_recompute_the_decision(self):
        expected = dict(expected_epoch=1058, expected_steps=20, expected_gamma=0.1,
                        expected_sigma=0.1, expected_ramp_steps=0, expected_ramp_mode="linear",
                        expected_min_progress_ratio=0., expected_min_speed_mps=1.5,
                        expected_speed_horizon_steps=10, expected_seed=42, expected_cfg_weight=1.8)
        audit = dict(epoch=1058, K=20, gamma=.1, sigma_score=.1, weight_kind="ema", finite=True,
                     native_pose_count=80, score_pose_count=80, evaluation_seed=42,
                     seed_policy="once_per_scenario_before_native_initialization",
                     near_horizon_ramp_steps=0, near_horizon_ramp_mode="linear", min_progress_ratio=0.,
                     speed_horizon_steps=10, min_speed_mps=1.5,
                     use_cfg=True, cfg_weight=1.8, effective_cfg_weight=1.8,
                     speed_gate_mode="launch_only", initial_planned_speed_mps=[1.],
                     initial_next_speed_mps=[.2], speed_gated=False, completed_steps=20)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "refinement_audit"
            folder.mkdir()
            def check(record, mode="launch_only", threshold=1.5):
                (folder / "frame.json").write_text(json.dumps(record))
                runner.check_flexible_audits(root, 1, **{**expected, "expected_speed_gate_mode": mode,
                                             "expected_min_speed_mps": threshold})
            check(audit)
            check({**audit, "initial_next_speed_mps": [1.2], "speed_gated": True, "completed_steps": 0})
            for change in (dict(speed_gated=True, completed_steps=0), dict(speed_gated="False"),
                           dict(cfg_weight=1.0), dict(effective_cfg_weight=1.0), dict(use_cfg=False),
                           dict(initial_next_speed_mps=None), dict(initial_next_speed_mps=[False]),
                           dict(initial_planned_speed_mps=[float("nan")])):
                with self.assertRaises(ValueError):
                    check({**audit, **change})
            legacy = {k: v for k, v in audit.items() if k not in ("speed_gate_mode", "initial_next_speed_mps")}
            check({**legacy, "speed_gated": True, "completed_steps": 0}, mode="all")
            check({**legacy, "min_speed_mps": 1.00000001}, mode="all", threshold=1.00000001)
