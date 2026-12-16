"""Offline checks for the paired, ungated Diffusion Planner protocol."""
import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dp_adapter as dp


def _seed(time, seed):
    return int(sha256(f"{seed}:{time}".encode()).hexdigest()[:16], 16) % (2**63 - 1)


class TestDP(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.zero, self.twenty = (Path(tmp.name) / name for name in ("k0", "k20"))
        for folder in (self.zero, self.twenty):
            (folder / "audit").mkdir(parents=True)
        self.token = "1af204fe409ab013"
        self.tokens = [self.token]
        self.proposal = [[float(i), 0.0, 1.0, 0.0] for i in range(80)]

    def _write(self, out, k, **changes):
        row = dict(token=self.token, k=k, seed=dp.SEED, method=dp.METHOD,
                   frames=4, skipped=0, updates=k*4, timestamp_us=7, first_seed=_seed(7, dp.SEED),
                   native=self.proposal)
        row.update(changes)
        (out / "audit" / f"{self.token}.json").write_text(json.dumps(row))

    def test_pair(self):
        for k, folder in [(0, self.zero), (20, self.twenty)]:
            cfg = dp.planner(folder, k, {})
            self.assertEqual(cfg["steps"], k)
            self.assertEqual(cfg["reference_seed"], 20260922)
            self.assertEqual(cfg["min_speed_mps"], 0)
            self.assertEqual(cfg["gamma"], .1)
            self._write(folder, k)
            self.assertEqual(dp.audit(folder, self.tokens, k),
                             dict(frames=4, skipped=0, active=4 if k else 0))
        self.assertEqual(dp.compare(self.zero, self.twenty, self.tokens)["exact"], 1)
        self._write(self.twenty, 20, timestamp_us=8, first_seed=_seed(8, dp.SEED))
        with self.assertRaisesRegex(ValueError, "timestamps"):
            dp.compare(self.zero, self.twenty, self.tokens)
        self.proposal[-1][0] += 1.
        self._write(self.twenty, 20)
        with self.assertRaisesRegex(ValueError, "mismatches"):
            dp.compare(self.zero, self.twenty, self.tokens)

    def test_invalid_audits(self):
        with self.assertRaises(ValueError):
            dp.audit(self.twenty, self.tokens, 20)
        for changes in (dict(skipped=1), dict(updates=79), dict(first_seed=1),
                        dict(native=self.proposal[:40]), dict(seed=0),
                        dict(method=dict(dp.METHOD, min_speed_mps=1.5))):
            self._write(self.twenty, 20, **changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                dp.audit(self.twenty, self.tokens, 20)

    def test_no_bypass(self):
        trace = dict(dp.METHOD, sigma=.1, requested_steps=20, completed_steps=20, disabled=False,
                     speed_gated=False, speed_gated_mask=[False], completed_steps_per_sample=[20],
                     progress_projection_applied_steps=0)
        dp.check_trace(trace, 20)
        dp.check_trace(dict(disabled=True, completed_steps=0), 0)
        with self.assertRaises(ValueError):
            dp.check_trace(trace, 0)
        for changes in (dict(speed_gated=True), dict(min_speed_mps=1.5), dict(completed_steps=19),
                        dict(completed_steps_per_sample=[0]), dict(gamma=.2)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                dp.check_trace(dict(trace, **changes), 20)

    def test_lazy_worker(self):
        ns = SimpleNamespace
        constructed = []

        class Base:
            def generate_planner_report(self, clear_stats):
                return ns(compute_trajectory_runtimes=[.1, .2])

        class FakePlanner:
            def __init__(self, **kw):
                constructed.append(kw)
                self._planner = ns()

            def initialize(self, _):
                pass

            def compute_planner_trajectory(inner, frame):
                model = inner._planner
                self.assertEqual(model.record_trace, frame.iteration.index == 0)
                model.last_baseline_ego = [ns(tolist=lambda: self.proposal)]
                model.last_refinement_trace = dict(disabled=True, completed_steps=0)
                return frame

        modules = {"nuplan.planning.simulation.observation.observation_type": ns(DetectionsTracks=object),
                   "nuplan.planning.simulation.planner.abstract_planner": ns(AbstractPlanner=Base),
                   "nuplan.planning.simulation.trajectory.trajectory_sampling": ns(TrajectorySampling=ns),
                   "score_function.planner.planner": ns(ScoreFunctionPlanner=FakePlanner),
                   "score_function.utils.sampling": ns(planner_seed=_seed),
                   "score_function.utils.train_utils": ns(file_hash=lambda _: "sha",
                        atomic_write=lambda p, obj: p.write_text(json.dumps(obj)))}
        assets = dict(config="cfg", weights="w", root=".", score_sha=["sha", "sha"])
        kwargs = dp.planner(self.zero, 0, assets)
        with patch.dict(sys.modules, modules):
            import dp_planner
            worker = dp_planner.MatchedDP(ns(scenario_name=self.token),
                                          **{k: v for k, v in kwargs.items() if not k.startswith("_")})
            self.assertFalse(constructed)
            worker.initialize(None)
            self.assertEqual(constructed[0]["future_trajectory_sampling"].num_poses, 80)
            for i in range(2):
                frame = ns(iteration=ns(index=i), history=ns(ego_states=[ns(time_point=ns(time_us=7+i))]))
                self.assertIs(worker.compute_planner_trajectory(frame), frame)
            worker.generate_planner_report()
        self.assertEqual(dp.audit(self.zero, self.tokens, 0), dict(frames=2, skipped=0, active=0))


if __name__ == "__main__":
    unittest.main()
