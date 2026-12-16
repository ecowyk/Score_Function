"""Exercise the full queue with a fake simulator and real receipt, pairing and summary code."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matrix as m
import suite


REAL_MAKE_JOB = m.make_job


class QueueTest(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.a = SimpleNamespace(root=self.root, run_dir=self.root / "exp", check_only=False,
                                 gpus="0,1", resume=False, overrides=None)
        self.data = dict(pairs=[["log", "one"], ["log", "two"]],
                         filter=dict(log_names=["log"], scenario_tokens=["one", "two"]))
        self.base = dict(cohorts={key: self.data for key in m.CELLS}, entry="/fake")
        self.calls = []
        self.fail = None
        for ctx in [patch.object(suite, "make_plan", side_effect=self.fake_plan),
                    patch.object(m, "preflight", side_effect=self.prepare),
                    patch.object(m, "make_job", return_value={}),
                    patch.object(m, "invoke", side_effect=self.launch),
                    patch.object(m, "evaluate", side_effect=self.evaluate),
                    patch.object(m.transfer, "compare", return_value={}),
                    patch.object(m.dp_adapter, "compare", return_value={}),
                    patch.object(m.r1_adapter, "compare", return_value={}),
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())]:
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def fake_plan(self, a):
        if not a.check_only and not a.resume:
            m.write(a.run_dir / "plan.json", self.base)
        return self.base

    def prepare(self, a, base, name, overrides):
        return dict(name=name, assets={}, signature=name,
                    reuse={k: self.root / f"old{k}" for k in (0, 20)} if name == "planr1" else {})

    def launch(self, v, op, entry, out, job, meta, gpus):
        name, key, k, smoke = [meta[x] for x in ("name", "key", "k", "smoke")]
        self.assertEqual(gpus, "0" if smoke else "0,1")
        self.assertIn(m.CHALLENGE[key.split("_")[1]], Path(out).parts)
        self.assertEqual(meta["method"]["min_speed_mps"], 0 if name == "dp" else 1.5)
        self.calls.append((name, key, k, smoke))
        if self.fail == (name, key, k, smoke):
            raise ValueError("synthetic failure")
        folder = Path(out)
        (folder / "launch").mkdir(parents=True)
        (folder / "launch/config.yaml").write_text("{}")
        m.write(folder / "protocol.json", meta)

    def evaluate(self, out, v, mode, cohort, k):
        name = v["name"]
        pairs = cohort["pairs"]
        value = 70 + k/10
        fields = {x: value for x in m.metrics.METRICS}
        details = {t: dict(fields, log_name=log, score=value) for log, t in pairs}
        return (dict(mode=mode, planner=m.names(name)[int(bool(k))], matched_scenarios=len(pairs),
                     pairs=pairs, score=value, failures=0, details=details, submetrics=fields),
                dict(frames=10, skipped=0, active=10 if k else 0))

    def test_complete_resume_recheck_and_tamper(self):
        self.assertEqual(suite.run(self.a), 0)
        rows = m.read(self.a.run_dir / "summary.json")
        self.assertEqual(len(rows), 42)
        self.assertEqual(sum(r["reused"] for r in rows), 1)
        self.assertEqual([r["planner"] for r in rows[::6]], list(m.FAMILIES))
        self.assertEqual(sum(not t[3] for t in self.calls), 82)
        self.assertEqual(sum(t[3] for t in self.calls), 14)
        self.assertEqual(self.calls[:2], [("planr1", "hard_R", k, True) for k in (0, 20)])
        self.assertFalse(any(t[:2] == m.R1_PAIR for t in self.calls))
        self.assertFalse((self.root / "old0").exists())
        self.assertEqual(suite.status(self.a.run_dir), "complete")
        with self.assertRaises(SystemExit):
            suite.run(self.a)
        self.calls.clear()
        self.a.resume = True
        self.assertEqual(suite.run(self.a), 0)
        self.assertEqual(self.calls, [])
        (Path(rows[-1]["k20_path"]) / "launch/config.yaml").write_text("different")
        self.assertEqual(suite.run(self.a), 1)
        self.assertEqual(suite.status(self.a.run_dir), "incomplete")

    def test_recover_one_arm_without_duplicate_k0(self):
        self.fail = ("plantf", "val_R", 20, False)
        self.assertEqual(suite.run(self.a), 1)
        self.assertEqual(len(m.read(self.a.run_dir / "summary.json")), 41)
        self.assertEqual(self.calls[-1][:2], ("dp", "val_R"))
        lost, self.fail = self.fail, None
        self.calls.clear()
        self.a.resume = True
        self.assertEqual(suite.run(self.a), 0)
        self.assertEqual(self.calls, [lost])

    def test_preflight_and_guard(self):
        self.a.check_only = True
        self.assertEqual(suite.run(self.a), 0)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.a.run_dir.exists())
        train = self.root / "outputs/score_aligned_1004/S10_G_flowdrive4s_b4096_wsd_20261216"
        train.mkdir(parents=True)
        m.write(train / "queue.json", dict(host=socket.gethostname(), state="running"))
        self.a.check_only = False
        with self.assertRaises(ValueError):
            suite.run(self.a)
        self.assertFalse(self.a.run_dir.exists())

    def test_hydra_modes_and_filters(self):
        from hydra import compose
        from omegaconf import OmegaConf
        cfg_dir = self.root / "config/simulation"
        cfg_dir.mkdir(parents=True)
        base = dict(self.base, entry=str(self.root / "entry.py"), database={k: "db" for k in m.CELLS})
        v = dict(name="dp", assets={}, resources=dict(builder=16, threads=16, gpu=1))
        for key in m.CELLS:
            split, mode = key.split("_")
            challenge = m.CHALLENGE[mode]
            target = "nuplan.IDMAgents" if mode == "R" else "nuplan.TracksObservation"
            cfg = OmegaConf.create(dict(job_name=challenge, observation={"_target_": target},
                  metric_aggregator={"weighted_average": {"challenge_name": challenge}},
                  scenario_builder={}, worker={}))
            with patch("hydra.compose", return_value=cfg) as call:
                # A minimal Hydra context plus fake defaults checks mode routing and option wiring.
                with patch("hydra.initialize_config_dir"):
                    job = REAL_MAKE_JOB(base, v, key, self.data, 20, m.location(self.root, key), False)
            self.assertIn("scenario_builder=" + ("nuplan" if split == "val" else "nuplan_challenge"),
                          call.call_args.kwargs["overrides"])
            self.assertEqual(job["planner"]["dp"]["min_speed_mps"], 0.0)
            self.assertEqual(job["scenario_filter"]["scenario_tokens"], ["one", "two"])
            self.assertEqual(m.smoke_cell(self.data)["filter"]["scenario_tokens"], ["one"])
