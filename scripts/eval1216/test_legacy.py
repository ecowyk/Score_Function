"""Dataset-free tests for the native model adapters and archive provenance."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import legacy


def model(name):
    feature = dict(history_horizon=2, future_horizon=8, sample_interval=.1)
    if name == "plantf":
        target = "src.models.planTF.planning_model.PlanningModel"
        feature["_target_"] = "src.feature_builders.nuplan_feature_builder.NuplanFeatureBuilder"
    else:
        target = "src.models.pluto.pluto_model.PlanningModel"
        feature.update(_target_="src.feature_builders.pluto_feature_builder.PlutoFeatureBuilder",
                       build_reference_line=True)
    return dict(_target_=target, feature_builder=feature, history_steps=21, future_steps=80)


def archive(name, path):
    if name == "urban":
        sampler = dict(num_poses=16, time_horizon=8)
        cfg = dict(_target_=legacy.URBAN, target_params=dict(future_trajectory_sampling=sampler))
        return dict(urban_driver_score=dict(steps=0, model_config=cfg, checkpoint_path=path))
    if name == "pdm":
        cfg = dict(_target_=legacy.PDM_MODEL, trajectory_sampling=dict(num_poses=16, interval_length=.5))
        planner = dict(pdm_open_planner=dict(_target_=legacy.PDM, model=cfg, checkpoint_path=path))
        return dict(native_score=dict(steps=0, native_planner_config=planner))
    if name == "plantf":
        cfg = dict(_target_=legacy.PLANTF, planner=model("plantf"), planner_ckpt=path)
        return dict(plantf_score=dict(steps=0, native_planner_config=dict(imitation_planner=cfg)))
    return dict(pluto_score=dict(steps=0, model_config=model("pluto"), checkpoint_path=path))


class LegacyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for code in set(legacy.CHECKOUTS.values()):
            (self.root / code).mkdir()
        self.exp = self.root / "exp"
        self.plan = self.exp / "random_baselines_1025_v1/plan.json"
        self.plan.parent.mkdir(parents=True)
        self.ckpt = self.root / "last.ckpt"
        self.ckpt.write_bytes(b"test checkpoint")
        self.digest = hashlib.sha256(self.ckpt.read_bytes()).hexdigest()
        self.rows = {variant: {"0": dict(planner=archive(name, str(self.ckpt)),
                                       simulation_history_buffer_duration=2.1),
                               "20": dict(invalid=True)}
                     for name, variant in legacy.VARIANTS.items()}
        self.rows["plantf_epoch17"] = {"0": dict(invalid=True)}
        self.save()
        env = patch.dict(os.environ, {"NUPLAN_EXP_ROOT": str(self.exp)})
        env.start()
        self.addCleanup(env.stop)

    def save(self):
        self.plan.write_text(json.dumps(dict(configs=self.rows, hashes={str(self.ckpt): self.digest})))

    def test_archived_native_planners(self):
        self.assertEqual(len(bytes.fromhex(legacy.PLUTO_SHA)), 32)
        with patch.object(legacy, "PLUTO_SHA", self.digest):
            for name in legacy.VARIANTS:
                with self.subTest(name=name):
                    assets = legacy.prepare(name, self.root, {})
                    self.assertEqual(assets["history"], 2.1)
                    self.assertEqual(assets["checkpoint_sha256"], self.digest)
                    self.assertEqual(assets["paths"][0], str(self.root / legacy.CHECKOUTS[name]))
                    self.assertEqual(assets["native_poses"], 80 if name in ("pluto", "plantf") else 16)
                    spec = legacy.planner(name, self.root, json.loads(json.dumps(assets)))
                    self.assertEqual(spec["_target_"], "legacy.native_only")
                    self.assertFalse(spec["_recursive_"])
                    self.assertNotIn("score", json.dumps(spec["config"]))
                    self.assertNotIn("steps", spec["config"])

    def test_checkpoint_move_preserves_historical_sha(self):
        dest = self.root / "moved.ckpt"
        self.ckpt.rename(dest)
        opts = {"checkpoint": str(dest)}
        self.assertEqual(legacy.prepare("plantf", self.root, opts)["native"]["planner_ckpt"], str(dest))
        dest.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            legacy.prepare("plantf", self.root, opts)

    def test_reject_wrong_native_arms_and_sampling(self):
        self.rows["urban_driver"]["0"]["planner"]["urban_driver_score"]["steps"] = 20
        del self.rows["plantf_epoch24"]
        self.save()
        with self.assertRaisesRegex(ValueError, "K0"):
            legacy.prepare("urban", self.root, {})
        with self.assertRaisesRegex(ValueError, "plantf_epoch24"):
            legacy.prepare("plantf", self.root, {"source": self.plan})
        pdm = legacy._extract("pdm", archive("pdm", "native"))
        pdm["model"]["trajectory_sampling"]["num_poses"] = 8
        with self.assertRaisesRegex(ValueError, "16 poses"):
            legacy._validate("pdm", pdm)

    def test_plan_tf_epoch_metadata(self):
        runtime = Obj(load_cpu=Mock())
        with patch.dict(sys.modules, {"urban_driver_score.runtime": runtime}):
            for epoch, step in ((17, 179674), (24, 179673)):
                runtime.load_cpu.return_value = dict(epoch=epoch, global_step=step)
                with self.assertRaisesRegex(ValueError, "epoch 24"):
                    legacy._verify_epoch(str(self.ckpt))
            runtime.load_cpu.return_value = dict(epoch=24, global_step=179674)
            legacy._verify_epoch(str(self.ckpt))
            legacy._verify_epoch(str(self.ckpt))
            self.assertEqual(runtime.load_cpu.call_count, 3)

    def test_pluto_native_has_no_rule_refinement(self):
        original = dict(pluto_planner=dict(_target_="src.planners.pluto_planner.PlutoPlanner",
                                          eval_num_frames=40, planner=model("pluto"), planner_ckpt="w"))
        cfg = legacy._extract("pluto", original)
        self.assertEqual(set(cfg), {"model_config", "checkpoint_path"})
        module = Obj(PlutoWithoutRefinementPlanner=Mock(), trajectory_from_local_poses=Mock())
        with patch.dict(sys.modules, {"pluto_score.planner": module}):
            native = legacy.native_only("pluto", cfg)
            module.PlutoWithoutRefinementPlanner.assert_called_once_with(model("pluto"), "w", device="cuda")
            legacy.rebuild("pluto", native, "poses", "input")
            module.trajectory_from_local_poses.assert_called_once_with("poses", "input")
        cfg["model_config"]["feature_builder"]["build_reference_line"] = False
        with self.assertRaisesRegex(ValueError, "reference line"):
            legacy._validate("pluto", cfg)

    def test_plantf_rebuild_preserves_ego(self):
        ego = object()
        data = Obj(history=Obj(ego_states=[ego]))
        states = [ego] + [object()] * 80
        native = Obj(_get_global_trajectory=Mock(return_value="global"))
        convert = Mock(return_value=states)
        poses = Obj(shape=(80, 3))
        modules = {"src.planners.planner_utils": Obj(global_trajectory_to_states=convert),
                   "nuplan.planning.simulation.trajectory.interpolated_trajectory":
                       Obj(InterpolatedTrajectory=lambda x: x),
                   "numpy": Obj(float64=float, asarray=Mock(return_value=poses),
                                isfinite=lambda x: Obj(all=lambda: True))}
        with patch.dict(sys.modules, modules):
            self.assertIs(legacy.rebuild("plantf", native, poses, data), states)
            native._get_global_trajectory.assert_called_once_with(poses, ego)
            convert.assert_called_once_with(global_trajectory="global", ego_history=[ego],
                                            future_horizon=8., step_interval=.1, include_ego_state=True)
            states[0] = object()
            with self.assertRaisesRegex(ValueError, "observed ego"):
                legacy.rebuild("plantf", native, poses, data)


if __name__ == "__main__":
    unittest.main()
