"""Offline tests of the matrix launcher against the original Hard K0 layout."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "flowdrive_k0")]
import fd_jobs as jobs


class JobTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.exp = Path(tmp.name).resolve()
        self.base = self.exp / "flowdrive_k0" / "01"
        self.run = self.base / "full" / jobs.CHALLENGE["NR"] / "test14-hard"
        for folder in ("audit", "launch"):
            (self.run / folder).mkdir(parents=True)
        self.a, self.b = "1" * 16, "2" * 16
        self.cohort = dict(filter=dict(scenario_tokens=[self.a, self.b]),
                           pairs=[["logA", self.a], ["logB", self.b]])
        self.assets = dict(checkpoint="model.pth", checkpoint_sha256="0" * 64,
                           config="config.json", weights="final_ema.pt", hashes=["c" * 64, "d" * 64])
        self.report = dict(pairs=self.cohort["pairs"], score=76.5, matched_scenarios=2, failures=0)
        for mock in (patch.dict(sys.modules, yaml=SimpleNamespace(safe_load=json.loads)),
                     patch.object(jobs, "evaluate", side_effect=lambda *args: self.report.copy())):
            mock.start()
            self.addCleanup(mock.stop)

    def save(self, name, value):
        (self.run / name).write_text(json.dumps(value))

    def fixture(self, k=0):
        self.k = k
        self.job = dict.fromkeys(jobs.SIM_KEYS, {})
        self.job.update(seed=20260922, job_name=jobs.CHALLENGE["NR"], run_metric=True,
                        scenario_builder={"data_root": "/test"}, scenario_filter=self.cohort["filter"],
                        metric_aggregator={"weighted": {"file_name": "new", "weight": 5}},
                        planner=jobs.planner(self.run, self.assets, k))
        saved = dict(self.job, scenario_filter=dict(scenario_tokens=[self.b, self.a]),
                     metric_aggregator={"weighted": {"file_name": "old", "weight": 5}})
        self.save("launch/config.yaml", saved)
        if k:
            meta = jobs.protocol("hard_NR", self.cohort, self.assets, k, False)
        else:
            # Recreate the historical K0 protocol independently of the matrix generator.
            meta = dict(mode="NR", stage="full", split="test14-hard", seed=20260922,
                        planner="flow_drive", post_mode=0, flow_steps=8, horizon_s=4,
                        checkpoint_blob=jobs.raw.BLOB, checkpoint_sha256=self.assets["checkpoint_sha256"],
                        upstream=jobs.raw.REVISION, sampler_seed="520 + iteration", tokens=[self.b, self.a])
        self.save("protocol.json", meta)
        self.save("result.json", dict(self.report, checkpoint_sha256=self.assets["checkpoint_sha256"]))
        for token, speed in ((self.a, 0.0), (self.b, 1.5)):
            row = dict(token=token, seed=520, steps=8, poses=40, states=41, post_mode=0,
                       checkpoint_blob=jobs.raw.BLOB, xy_yaw_sha256="a" * 64)
            if k:
                if self.assets.get("native_4s"):
                    row["score_grid"] = "native40"
                if "min_speed_mps" in self.assets:
                    row["min_speed_mps"] = self.assets["min_speed_mps"]
                gated = speed < self.assets.get("min_speed_mps", 1.5)
                row.update(score_conv=jobs.METHOD["score_conv"], score_hashes=self.assets["hashes"], score_steps=0 if gated else 20,
                           gated=gated, speed_mps=speed, frames=3,
                           skipped=int(gated), final_sha256=("a" if gated else "b") * 64)
            self.save(f"audit/{token}.json", row)

    def validate(self):
        return jobs.validate(self.run, self.job, "hard_NR", self.cohort,
                             self.assets, self.k, receipt=True)

    def reject(self, name, *changes):
        original = jobs.read(self.run / name)
        for change in changes:
            with self.subTest(name=name, change=change):
                self.save(name, dict(original, **change))
                with self.assertRaises(ValueError):
                    self.validate()
        self.save(name, original)

    def test_reuse_old_hard_without_token_order_dependency(self):
        self.fixture()
        (self.base.parent / "02").mkdir()  # Newer run has no receipt.
        self.assertEqual(list(jobs.hard_candidates(self.exp, "NR")), [self.run])
        self.assertEqual(list(jobs.hard_candidates(self.exp, "R", self.base)), [])
        result, digests = self.validate()
        self.assertEqual(result["score"], 76.5)
        self.assertEqual(digests, {self.a: "a" * 64, self.b: "a" * 64})
        jobs.evaluate.assert_called_once_with(self.run, "NR", [self.b, self.a], "flow_drive")

    def test_reject_protocol_drift_incomplete_and_duplicate_receipts(self):
        self.fixture()
        self.reject("protocol.json", dict(seed=42), dict(stage="smoke"), dict(post_mode=1),
                    dict(tokens=[self.a, self.a]), dict(tokens=[self.a]))
        self.reject("launch/config.yaml", dict(run_metric=False), dict(scenario_builder={}),
                    dict(metric_aggregator={"weighted": {"weight": 4}}))
        self.reject("result.json", dict(score=76), dict(matched_scenarios=1), dict(failures=1),
                    dict(pairs=self.cohort["pairs"][:1] * 2), dict(checkpoint_sha256="x"))
        self.report["pairs"] = [["wrong", self.a], ["logB", self.b]]
        with self.assertRaisesRegex(ValueError, "identity"):
            self.validate()

    def test_k20_gate_and_steps(self):
        self.fixture(20)
        result, _ = self.validate()
        self.assertEqual((result["frames"], result["skipped"], result["skip_rate"]), (6, 1, 1 / 6))
        self.reject("protocol.json", dict(refinement=dict(jobs.METHOD, score_grid="padded")))
        self.reject(f"audit/{self.a}.json", dict(final_sha256="b" * 64), dict(skipped=0), dict(gated=1))
        self.reject(f"audit/{self.b}.json", dict(score_steps=19), dict(speed_mps=1.49), dict(score_conv="old"),
                    dict(score_hashes=[]), dict(frames=0), dict(frames=1.5), dict(skipped=3),
                    dict(skipped=False), dict(xy_yaw_sha256=""))
        (self.run / "audit" / f"{self.b}.json").unlink()
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.validate()

    def test_reject_full_without_any_active_frame(self):
        self.fixture(20)
        for token in (self.a, self.b):
            path = f"audit/{token}.json"
            row = jobs.read(self.run / path)
            self.save(path, dict(row, gated=True, score_steps=0, speed_mps=0.1, skipped=3,
                                 final_sha256=row["xy_yaw_sha256"]))
        with self.assertRaisesRegex(ValueError, "no active"):
            self.validate()

    def test_gate_choice_is_verified_in_config_protocol_and_audit(self):
        for threshold in (1.5, 0.0):
            self.assets.update(native_4s=True, min_speed_mps=threshold)
            self.fixture(20)
            result, _ = self.validate()
            self.assertEqual(result["skipped"], int(threshold > 0))
            planner = self.job["planner"]["flow_drive"]
            method = jobs.read(self.run / "protocol.json")["refinement"]
            self.assertEqual(planner["min_speed_mps"], threshold)
            self.assertEqual(method, dict(jobs.METHOD, score_grid="native40", min_speed_mps=threshold))
            wrong = 1.5 - threshold
            self.reject("protocol.json", dict(refinement=dict(method, min_speed_mps=wrong)))
            self.reject("launch/config.yaml", dict(planner={"flow_drive": dict(planner, min_speed_mps=wrong)}))
            audit = f"audit/{self.a}.json"
            self.reject(audit, dict(min_speed_mps=wrong), dict(min_speed_mps=None))
            incomplete = jobs.read(self.run / audit)
            incomplete.pop("min_speed_mps")
            self.save(audit, incomplete)
            with self.assertRaisesRegex(ValueError, "audited speed gate"):
                self.validate()
        self.assertEqual(jobs.METHOD["min_speed_mps"], 1.5)
        for invalid in (False, -1.0, 0.5, "1.5"):
            with self.assertRaisesRegex(ValueError, "Unsupported speed gate"):
                jobs.score_method(dict(min_speed_mps=invalid))

    def test_ungated_rejects_first_or_later_skips(self):
        self.assets.update(native_4s=True, min_speed_mps=0.0)
        self.fixture(20)
        result, _ = self.validate()
        self.assertEqual((result["frames"], result["skipped"], result["skip_rate"]), (6, 0, 0.0))
        self.reject(f"audit/{self.a}.json", dict(skipped=1), dict(score_steps=0),
                    dict(gated=True, score_steps=0, skipped=1, final_sha256="a"*64))

    def test_worker_limits(self):
        cases = [(8, 8, 160, 120, 60), (8, 4, 15, 15, 7), (1, 1, 32, 2, 1), (8, 2, 64, 32, 16)]
        for gpus, per_gpu, limit, threads, slots in cases:
            b = jobs.resources(gpus, per_gpu, limit)
            self.assertEqual((b["threads"], b["max_concurrent"], b["gpu"]), (threads, slots, 1 / per_gpu))
            self.assertLessEqual(b["builder"], min(16, threads))
        for invalid in [(0, 1, 8), (2, 3, 8), (2, 4, 1)]:
            with self.assertRaises(ValueError):
                jobs.resources(*invalid)


class SpeedRefinementTest(unittest.TestCase):
    def test_stationary_proposal_runs_all_twenty_updates_only_without_gate(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("The CPU refinement test requires torch")
        # Only external simulator/FlowDrive imports are stubbed. Use the real
        # normalization, gate and MDI loop on CPU with a constant Score.
        stubs = {
            "nuplan.planning.simulation.trajectory.interpolated_trajectory":
                SimpleNamespace(InterpolatedTrajectory=object),
            "flow_drive.utils.train_utils": SimpleNamespace(set_seed=None),
            "fd_planner": SimpleNamespace(FlowDriveRaw=object, outputs_to_trajectory=None),
        }
        with patch.dict(sys.modules, stubs), patch.object(sys, "path", [str(HERE.parents[1]), *sys.path]):
            from fd_scored import refine

        calls = []
        def branch(x, scene, route):
            calls.append(x)
            score = torch.zeros_like(x)
            score[..., 0] = 1
            return score

        normalizer = SimpleNamespace(mean=torch.zeros(1, 4), std=torch.ones(1, 4))
        stationary = torch.zeros(1, 40, 3)
        args = stationary, branch, normalizer, torch.zeros(1, 107, 192), torch.zeros(1, 192)
        gated, trace = refine(*args, min_speed_mps=1.5, audit_speed=True)
        self.assertIs(gated, stationary)
        self.assertTrue(trace["speed_gated"])
        self.assertEqual(len(calls), 0)
        updated, trace = refine(*args, min_speed_mps=0.0, audit_speed=True)
        self.assertEqual(trace["initial_planned_speed_mps"], [0.0])
        self.assertFalse(trace["speed_gated"])
        self.assertEqual((len(calls), trace["completed_steps"]), (20, 20))
        torch.testing.assert_close(updated[..., 0], torch.full((1, 40), 0.02))


if __name__ == "__main__":
    unittest.main()
