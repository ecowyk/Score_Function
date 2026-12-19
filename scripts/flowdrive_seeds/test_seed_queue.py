"""Linux/Python 3.9 smoke and recovery checks with synthetic nuPlan reports."""
from __future__ import annotations

import contextlib
import fcntl
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_queue as q
import fd_cohorts
import test_k20


class SeedQueueTest(unittest.TestCase):
    def setUp(self):
        base = self.base = test_k20.PipelineTest()
        self.addCleanup(base.doCleanups)
        base.setUp()
        base.run_pipeline()  # Full predecessor mock including the actual original state and receipts.
        self.a, self.root = base.args, base.out / q.SUBDIR
        self.a.resume = False
        self.events = []
        self.fail = None
        self.bad = None
        model = SimpleNamespace(__abstractmethods__=set())
        for ctx in (
            patch.dict(q.os.environ, NUPLAN_MAPS_ROOT="maps", PYTHONPATH="mocks"),
            patch.dict(sys.modules, seed_planner=SimpleNamespace(SeedRaw=model, SeedScore=model)),
            patch.object(q, "local_jobs", return_value=[]),
            patch.object(q.m, "run_process", side_effect=self.sim),
            patch.object(fd_cohorts, "_filter", return_value=dict(scenario_tokens=base.fx.cohort["filter"]["scenario_tokens"])),
            patch.object(fd_cohorts, "_rows", side_effect=q.read),
            patch.dict(fd_cohorts.SPLITS, {key: (value[0], 2, value[2]) for key, value in fd_cohorts.SPLITS.items()}),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def sim(self, entry, job, out, ids, meta):
        smoke = meta["stage"] == "smoke"
        self.assertEqual(meta["seed"], 20260922)
        planner = job["planner"]["flow_drive"]
        seed = planner["sampler_master"]
        arm = meta["arm"]
        self.assertEqual(meta["sampler_seed"], f"{seed} + iteration")
        self.assertEqual(seed, meta["sampler_master"])
        self.assertEqual(planner["_target_"], "seed_planner.SeedRaw" if arm == "k0" else "seed_planner.SeedScore")
        self.assertEqual(ids, "0" if smoke else self.a.gpus)
        if arm == "k0":
            self.assertNotIn("score_checkpoint", planner)
        else:
            self.assertEqual(planner["min_speed_mps"], 1.5 if arm == "gated" else 0.)
            self.assertTrue(planner["native_4s"])
        if not smoke:
            self.assertEqual(meta["budget"], dict(gpu=.125, cpu=2, threads=120, max_concurrent=60,
                                                  builder=16, callbacks=4))
        if arm == "ungated":
            s = q.read(self.root / "state.json")
            self.assertEqual(s["gated"], 30)  # includes checking the first ungated smoke
            self.assertEqual(sum(v["n"] for v in q.read(self.root/"summary.json").values()), 30)
        event = (arm, seed, meta["split"], meta["mode"], smoke)
        self.events.append(event)
        self.base.fx.simulate(entry, job, out, ids, meta)
        if self.fail == event:
            raise RuntimeError("interrupted")
        for path in (out / "audit").glob("*.json"):
            audit = q.read(path)
            audit["seed"] = 520 if self.bad == "audit" else seed
            if seed != 520 and self.bad != "noise":
                audit["xy_yaw_sha256"] = f"{seed:064x}"
            q.m.write(path, audit)
        if self.bad == "yaml":
            wrong = q.read(out/"launch/config.yaml")
            wrong["planner"]["flow_drive"]["sampler_master"] = 99
            q.m.write(out/"launch/config.yaml", wrong)

    def launch(self):
        with contextlib.redirect_stdout(io.StringIO()):
            q.run(self.a, self.root)

    def test_keep_actual_gpu_and_cpu_limits(self):
        for per_gpu, threads in [(8, 120), (8, 96), (4, 100), (1, 16)]:
            original = q.m.resources(8, per_gpu, threads)
            self.assertEqual(q.inherited_budget(original), original)
        with patch.object(q.m, "cpu_cap", return_value=64):
            with self.assertRaisesRegex(ValueError, "Resource mismatch"):
                q.inherited_budget(q.m.resources(8, 8, 120))

    def test_gate_barrier_and_all_five_masters(self):
        before = {p: p.stat().st_mtime_ns for p in self.base.grid.rglob("*")}
        self.launch()
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.base.grid.rglob("*")})
        state = q.read(self.root/"state.json")
        self.assertEqual((state["state"], state["gated"], state["ungated"], state["verified"], state["reused"]),
                         ("complete", 30, 30, 90, 12))
        self.assertEqual(len(self.events), 81)
        self.assertEqual(len([e for e in self.events if e[0] == "k0" and not e[-1]]), 30)
        raw = [e for e in self.events if not e[-1]]
        self.assertEqual({x[1] for x in raw[:9]}, set(q.MASTERS))
        self.assertTrue(all(x[2:4] == ("test14-random", "NR") for x in raw[:9]))
        self.assertEqual(len(raw), 78)
        self.assertFalse(any(e[1] == 520 and e[0] != "k0" for e in raw))
        self.assertTrue(all(e[0] != "ungated" for e in raw[:54]))
        self.assertTrue(all(e[0] == "ungated" for e in raw[54:]))
        sm = q.read(self.root/"summary.json")
        for key in q.CELLS:
            self.assertEqual(sm[key]["gated_delta_mean"], 1.)
            self.assertEqual(sm[key]["ungated_delta_mean"], -1.)
            self.assertEqual(sm[key]["gated_minus_ungated_mean"], 2.)
            self.assertEqual(sm[key]["n_ungated"], 5)
            self.assertEqual(sm[key]["mismatches"], 0)
        self.assertEqual(len(list((self.root/"pairs").rglob("*.csv"))), 90)
        self.assertEqual(len(self.base.training), 1)
        self.events.clear()
        self.a.resume = True
        self.launch()
        self.assertFalse(self.events)
        self.assertEqual(len(self.base.training), 1)

    def test_one_failed_gated_job_reuses_k0_and_finishes_first_phase(self):
        self.fail = ("gated", q.MASTERS[2], "test14-random", "NR", False)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.launch()
        self.assertFalse(any(e[0] == "ungated" for e in self.events))
        self.assertEqual(q.read(self.root/"state.json")["state"], "failed")
        self.assertEqual(q.read(self.root/"summary.json")["random_NR"]["n"], 2)
        old = q.read(self.root/"state.json")["out"]
        expected, self.fail, self.a.resume = self.fail, None, True
        self.events.clear()
        self.launch()
        self.assertEqual(self.events[0], expected)
        self.assertTrue(Path(old).is_dir())
        self.assertFalse((Path(old)/"result.json").is_file())

    def test_no_early_ungated_job_or_repeat_on_phase_two_recovery(self):
        self.fail = ("ungated", q.MASTERS[1], "test14-random", "NR", False)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.launch()
        self.events.clear()
        self.fail, self.a.resume = None, True
        self.launch()
        self.assertTrue(all(e[0] == "ungated" for e in self.events))
        self.assertEqual(len(self.events), 24)

    def test_predecessor_and_parent_lock(self):
        lock = self.base.out.parent / ("." + self.base.out.name + ".pipeline.lock")
        with lock.open("a") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with patch.object(q.time, "sleep", side_effect=lambda _: fcntl.flock(fd, fcntl.LOCK_UN)) as wait:
                self.bad = "yaml"
                with self.assertRaisesRegex(ValueError, "Changed master"):
                    self.launch()
                wait.assert_called_once()
        self.assertEqual(len(self.events), 1)

    def test_failed_or_missing_original_blocks_all_new_jobs(self):
        q.m.write(self.base.grid/"state.json", dict(state="failed", error="test"))
        with self.assertRaisesRegex(ValueError, "did not finish"):
            self.launch()
        self.assertFalse(self.events)

    def test_changed_prior_score_rejected(self):
        path = self.base.grid/"summary.json"
        summary = q.read(path)
        summary["random_NR"]["gated"] += .5
        q.m.write(path, summary)
        with self.assertRaisesRegex(ValueError, "Original summary mismatch"):
            self.launch()
        self.assertFalse(self.events)

    def test_wrong_sampler_or_repeated_trajectory_set(self):
        self.bad = "audit"
        with self.assertRaisesRegex(ValueError, "Wrong sampler audit"):
            self.launch()
        self.bad, self.a.resume = "noise", True
        with self.assertRaisesRegex(ValueError, "identical K0"):
            self.launch()
        self.assertFalse(any(e[0] == "ungated" for e in self.events))


if __name__ == "__main__":
    unittest.main()
