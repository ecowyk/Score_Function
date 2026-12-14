"""CPU frame accounting tests, with the external nuPlan stack stubbed only at its boundary."""
import importlib.util
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from scripts.ablation_1214.frames import FrameLog, aggregate, archived_flow


def frame(i, start=10):
    ego = Obj(time_point=Obj(time_us=start + i))
    return Obj(iteration=Obj(index=i), history=Obj(ego_states=[ego]))


def trace(*, gated=False, count=2, ego=0., nbr=0., **kwargs):
    data = dict(speed_gated=gated, completed_steps=0 if gated else 20,
                sample_sha256="a" * 64, mask_sha256="b" * 64, step1_error=None if gated else 0.,
                schedule=dict(alpha_t0=.95, sigma_t0=.095, sigma_tilde=.1, t0=.025),
                ego_xy_m=ego, neighbor_xy_m=nbr if count else None, valid_neighbors=count)
    return {**data, **kwargs}


class FrameTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def record(self, rows, start=10):
        log = FrameLog(self.root / "frames")
        for i, row in enumerate(rows):
            log.record(frame(i, start), row)
        log.finish(len(rows))
        return log.path

    def test_actual_gate_is_frame_weighted_and_first_sample_is_order_independent(self):
        a = self.record([trace(ego=3., count=1, nbr=4., step1_error=1e-7),
                         trace(gated=True, count=3), trace(count=0)])
        b = self.record([trace(gated=True, count=4)], start=40)
        def measure():
            return aggregate(self.root, 2, "dp_native_joint", 1.5, paired_check=True)
        stats = measure()
        self.assertEqual((stats["scope"], stats["frames"], stats["skipped"], stats["skip_rate"]),
                         ("all_frames", 4, 2, .5))
        self.assertEqual((stats["ego_xy_m"], stats["neighbor_xy_m"], stats["valid_neighbors"]),
                         (.75, .5, 8))
        self.assertEqual((stats["step1_checks"], stats["max_step1_error"]), (2, 1e-7))
        a.rename(a.with_name("zzz.jsonl"))
        b = b.rename(b.with_name("000.jsonl"))
        self.assertEqual(measure(), stats)
        b.write_text(b.read_text().replace("a" * 64, "1" * 64))
        self.assertNotEqual(measure()["first_samples_sha256"], stats["first_samples_sha256"])

    def test_incomplete_or_repeated_calls_rejected(self):
        log = FrameLog(self.root / "frames")
        log.record(frame(0), trace())
        with self.assertRaisesRegex(ValueError, "coverage"):
            log.finish(2)
        with self.assertRaisesRegex(ValueError, "expected 1 frame"):
            aggregate(self.root, 1, "ours", 0.)
        log.record(frame(0), trace())
        log.finish(2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            aggregate(self.root, 1, "ours", 0.)
        log.path.write_text(log.path.read_text().rsplit("\n", 2)[0])
        with self.assertRaisesRegex(ValueError, "truncated"):
            aggregate(self.root, 1, "ours", 0.)

    def test_skip_step_mask_schedule_and_neighbor_checks(self):
        for reason, bad in (
            ("gating", trace(gated=True)), ("steps", trace(completed_steps=19)),
            ("step-1", trace(step1_error=1.01e-6)), ("step-1", trace(step1_error=None)),
            ("mask", trace(mask_sha256="")), ("displacement", trace(nbr=.01)),
            ("schedule", trace(schedule={**trace()["schedule"], "sigma_t0": .1})),
        ):
            with self.subTest(reason=reason):
                p = self.record([bad])
                with self.assertRaisesRegex(ValueError, reason):
                    aggregate(self.root, 1, "dp_native_frozen_nbr", 0., paired_check=True)
                p.unlink()
        self.record([trace(count=0, completed_steps=0)])
        stats = aggregate(self.root, 1, "k0", 0., paired_check=True)
        self.assertIsNone(stats["neighbor_xy_m"])
        self.assertEqual(stats["ego_xy_m"], 0)

    def test_flow_passthrough_identity_no_rng_and_archived_scope(self):
        # Same coordinates in a newly constructed trajectory are NOT a skipped update.
        class OriginalFlow:
            def __init__(self, *, steps):
                self.steps = steps

            def initialize(self, initialization):
                self.iterations = []

            def refine_native(self, native, current_input):
                self.iterations.append(current_input.iteration.index)
                return native if len(self.iterations) == 1 else list(native)

            def generate_planner_report(self, clear_stats=True):
                return Obj(compute_trajectory_runtimes=self.iterations)

        path = Path(__file__).resolve().parents[1] / "scripts/ablation_1214/flow.py"
        spec = importlib.util.spec_from_file_location("stubbed_flow_wrapper", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"flow_score.planner": Obj(FlowScorePlanner=OriginalFlow)}):
            spec.loader.exec_module(module)
        old = random.getstate()
        native = [1.]
        planner = module.AuditedFlow(frame_dir=self.root / "frames", steps=20)
        planner.initialize(None)
        self.assertIs(planner.refine_native(native, frame(0)), native)
        self.assertIsNot(planner.refine_native(native, frame(1)), native)
        self.assertEqual(planner.generate_planner_report().compute_trajectory_runtimes, [0, 1])
        self.assertEqual(random.getstate(), old)
        audit = self.root / "refinement_audit/first.json"
        audit.parent.mkdir()
        audit.write_text(json.dumps(dict(speed_gated=True, completed_steps=0, timestamp_us=10)))
        self.assertEqual(aggregate(self.root, 1, "ours", 3.)["skip_rate"], .5)
        archived = archived_flow(self.root, 1)
        self.assertEqual((archived["scope"], archived["skip_rate"]), ("first_frame", 1.))
        audit.write_text(json.dumps(dict(speed_gated=False, completed_steps=20, timestamp_us=10)))
        with self.assertRaisesRegex(ValueError, "disagreement"):
            aggregate(self.root, 1, "ours", 3.)
