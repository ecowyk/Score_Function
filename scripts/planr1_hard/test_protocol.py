"""Offline contract tests. Run with python3 -B -m unittest test_protocol."""
import copy
import hashlib
import json
import math
import re
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from . import r1_protocol as protocol
else:
    import r1_protocol as protocol


NATIVE = Path(__file__).resolve().parent / "r1_native"
START = 1621960740300132
CKPT = "f" * 64


def tokens():
    # Only extract the flat, optionally quoted list in the vendored fixture.
    block = (NATIVE / "test14-hard.yaml").read_text().split("scenario_tokens:\n")[1]
    return re.findall(r'^  - "?([0-9a-f]{16})"?$', block.split("\nlog_names:")[0], re.M)


def native():
    return dict(times=[START + i * 500000 for i in range(17)],
                poses=[[i * 1.5, 0.0, math.pi] for i in range(17)])


def audit(token, k, **updates):
    row = dict(token=token, k=k, seed=20260922, checkpoint=CKPT,
               frames=5, skipped=0, gated=False, executed=k, native=native(),
               speed=1.5 if k else None, output_size=80 if k else 16)
    row.update(updates)
    return row


class InputTests(unittest.TestCase):
    def test_bundled_split_and_vocabulary(self):
        ids = tokens()
        self.assertEqual(len(set(ids)), 272)
        self.assertEqual(protocol.hard_tokens(ids), ids)
        self.assertEqual(protocol.hard_tokens(ids[::-1]), ids[::-1])
        digest = hashlib.sha256((NATIVE / "tokens_1024.pt").read_bytes()).hexdigest()
        self.assertEqual(digest, protocol.TOKEN_SHA)

    def test_missing_duplicate_and_substituted_scenarios(self):
        ids = tokens()
        for altered in (ids[:-1], ids[:-1] + ids[:1], ids[:-1] + ["0" * 16]):
            with self.subTest(last=altered[-1]), self.assertRaises(ValueError):
                protocol.hard_tokens(altered)

    def test_timestamp_grid_has_anchor_and_eight_second_horizon(self):
        for size, dt in ((16, 500000), (80, 100000)):
            times = [START + i * dt for i in range(size + 1)]
            times[1] += 2
            times[-1] -= 2
            protocol.check_grid(times, START, size)
            for bad in (times[1:], times[:-1], times + [times[-1]], [START + 3] + times[1:],
                        times[:2] + [times[2] - 3] + times[3:]):
                with self.subTest(size=size, length=len(bad)), self.assertRaises(ValueError):
                    protocol.check_grid(bad, START, size)
        with self.assertRaises(ValueError):
            protocol.check_grid([START + 1000000 * i for i in range(9)], START, 8)


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def save(self, token, k, **updates):
        protocol.write(self.folder / (token + ".json"), audit(token, k, **updates))

    def check(self, ids, k):
        return protocol.read_audit(self.folder, ids, k, CKPT)

    def test_native_k0_and_gate_boundary(self):
        self.save("a", 0)
        self.save("b", 0)
        initial, counts = self.check(["a", "b"], 0)
        self.assertEqual(counts, dict(frames=10, skipped=0, active=0))
        self.save("a", 20, speed=1.49999, gated=True, executed=0, output_size=16, skipped=3)
        self.save("b", 20, speed=1.5, frames=7, skipped=2)
        refined, counts = self.check(["a", "b"], 20)
        self.assertEqual(counts, dict(frames=12, skipped=5, active=7))
        self.assertEqual(initial, refined)

    def test_all_gated_allowed_only_in_single_scenario_smoke(self):
        bypass = dict(speed=0, gated=True, executed=0, output_size=16, skipped=5)
        self.save("a", 20, **bypass)
        self.assertEqual(self.check(["a"], 20)[1]["active"], 0)
        self.save("b", 20, **bypass)
        with self.assertRaisesRegex(ValueError, "No active"):
            self.check(["a", "b"], 20)

    def test_incomplete_or_stale_audits(self):
        self.save("a", 0)
        for expected in (["a", "b"], ["b"]):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.check(expected, 0)
        self.save("b", 0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.check(["a"], 0)

    def test_corrupted_frame_metadata(self):
        for updates in (dict(token="b"), dict(k=0), dict(seed=9), dict(checkpoint="other"),
                        dict(frames=0), dict(frames=True), dict(skipped=-1), dict(skipped=5),
                        dict(skipped=0.5), dict(gated=0), dict(output_size=16),
                        dict(executed=19), dict(speed=1.49999),
                        dict(speed=1.5, gated=True, executed=0, skipped=1, output_size=16),
                        dict(speed=-1, gated=True, executed=0, skipped=1, output_size=16),
                        dict(speed=0, gated=True, executed=0, skipped=0, output_size=16)):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                (self.folder / "a.json").write_text(json.dumps(dict(audit("a", 20), **updates)))
                self.check(["a"], 20)

    def test_k0_cannot_run_or_skip_refinement(self):
        for updates in (dict(skipped=1), dict(speed=0.0), dict(executed=20),
                        dict(gated=True, skipped=1), dict(output_size=80)):
            self.save("a", 0, **updates)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.check(["a"], 0)

    def test_bad_native_grid_shape_or_nonfinite(self):
        for field, value in (("times", START), ("poses", [0, 0]), ("poses", [1, 0, math.nan])):
            row = audit("a", 20)
            row["native"][field][-1] = value
            (self.folder / "a.json").write_text(json.dumps(row))
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.check(["a"], 20)

    def test_nonfinite_write_does_not_replace_previous_audit(self):
        self.save("a", 0)
        with self.assertRaises(ValueError):
            self.save("a", 20, speed=math.inf)
        self.assertEqual(protocol.read(self.folder / "a.json"), audit("a", 0))


class ComparisonTests(unittest.TestCase):
    def test_angle_wrap_and_late_waypoint_errors(self):
        before = {t: native() for t in ("z", "a", "ok")}
        after = copy.deepcopy(before)
        after["ok"]["poses"][-1][2] = -math.pi
        after["ok"]["poses"][0][0] += 1e-5
        after["z"]["poses"][-1][:2] = [24.000008, 0.000008]
        after["a"]["poses"][7][2] += 2e-5
        diff = protocol.compare_first(before, after)
        self.assertEqual(diff["count"], 3)
        self.assertEqual(diff["mismatches"], ["a", "z"])
        self.assertAlmostEqual(diff["max_xy_m"], math.sqrt(2) * 8e-6, places=12)
        self.assertAlmostEqual(diff["max_heading_rad"], 2e-5, places=12)

    def test_mismatched_scenes_or_timestamps_are_not_comparable(self):
        with self.assertRaisesRegex(ValueError, "tokens"):
            protocol.compare_first({"a": native()}, {"b": native()})
        shifted = native()
        shifted["times"][8] += 1
        with self.assertRaisesRegex(ValueError, "Time mismatch"):
            protocol.compare_first({"a": native()}, {"a": shifted})


class LaunchTests(unittest.TestCase):
    def test_resource_caps(self):
        self.assertEqual(protocol.budget(8, 1, 128),
                         dict(threads=16, builder=16, gpu=1.0, concurrency=8))
        self.assertEqual(protocol.budget(8, 4, 7),
                         dict(threads=7, builder=7, gpu=0.25, concurrency=3))
        self.assertEqual(protocol.budget(8, 8, 256),
                         dict(threads=120, builder=16, gpu=0.125, concurrency=60))
        self.assertEqual(protocol.budget(1, 8, 64),
                         dict(threads=15, builder=2, gpu=0.125, concurrency=7))
        for args in ((0, 1, 32), (1, 3, 32), (8, 2, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                protocol.budget(*args)

    def test_smoke_and_full_nr_job_contract(self):
        # Stub only the configuration boundary. No nuPlan, Hydra or CUDA required.
        challenge = "closed_loop_nonreactive_agents"
        ids = tokens()
        filt = dict(scenario_tokens=ids, scenario_types=list(range(14)), timestamp_threshold_s=15,
                    remove_invalid_goals=True, shuffle=False, limit_total_scenarios=None,
                    num_scenarios_per_type=None)
        for smoke, k in ((True, 0), (False, 20)):
            cfg = SimpleNamespace(scenario_builder=SimpleNamespace(), worker=SimpleNamespace())
            compose = Mock(return_value=cfg)
            result = dict(job_name=challenge, observation={"_target_": "example.TracksObservation"},
                          metric_aggregator={"nr": dict(challenge_name=challenge)})
            hydra = SimpleNamespace(compose=compose, initialize_config_dir=lambda **kw: nullcontext())
            omega = SimpleNamespace(OmegaConf=SimpleNamespace(to_container=Mock(return_value=result)))
            with patch.dict(sys.modules, {"hydra": hydra, "omegaconf": omega}):
                job = protocol.build_job(Path("/devkit/run.py"), Path("/db"), Path("/out"),
                                         filt, k, {}, protocol.budget(8, 2, 32), smoke)
            self.assertEqual(cfg.seed, 20260922)
            self.assertEqual(cfg.simulation_history_buffer_duration, 2.0)
            self.assertEqual(cfg.scenario_builder.max_workers, 1 if smoke else 16)
            worker = "sequential" if smoke else "ray_distributed"
            self.assertIn("worker=" + worker, compose.call_args.kwargs["overrides"])
            self.assertEqual(job["scenario_filter"]["scenario_tokens"], ids[:1] if smoke else ids)
            self.assertEqual(job["planner"]["planr1_il"]["steps"], k)
            self.assertEqual(job["number_of_gpus_allocated_per_simulation"], 1 if smoke else 0.5)
            self.assertEqual(job["number_of_cpus_allocated_per_simulation"], 1 if smoke else 2)
            self.assertTrue(job["run_metric"] and job["exit_on_failure"])


if __name__ == "__main__":
    unittest.main()
