"""Read-only archive and six-cell planner checks using simulated nuPlan I/O."""
import contextlib
import io
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_adapter as a
import r1_run

p = a.proto
metrics = a.r1_metrics


class PlanR1Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.exp = self.root / "exp"
        self.parent = self.exp / "planr1_hard_nr"
        self.parent.mkdir(parents=True)
        self.tokens = sorted(re.findall(r'^  - "?([0-9a-f]{16})"?$', r1_run.FILTER.read_text(), re.M))
        p.hard_tokens(self.tokens)
        self.filter = dict(scenario_tokens=self.tokens)
        self.cohort = dict(filter=self.filter, pairs=[["log", t] for t in self.tokens])
        self.assets = dict(checkpoint="/old/pre-training.ckpt", ckpt_sha=r1_run.SHA256,
                           config="/old/config.json", weights="/old/final_ema.pt", score_sha=["a"*64, "b"*64])
        # A new install may keep the same pinned weights at a different path.
        self.new = dict(self.assets, checkpoint="/new/pre-training.ckpt")
        for mock in (patch.object(a, "_yaml", side_effect=p.read),
                     patch.object(metrics, "_rows", side_effect=p.read),
                     patch.object(r1_run, "build_job", return_value={}),
                     patch.object(r1_run, "run_process", side_effect=self.simulate)):
            mock.start()
            self.addCleanup(mock.stop)

    def simulate(self, entry, job, out, gpus, meta):
        k = meta["k"]
        tokens = self.tokens[:1] if meta["label"].startswith("smoke") else self.tokens
        for name in ("audit", "launch", "aggregator_metric"):
            (out / name).mkdir(parents=True)
        p.write(out / "protocol.json", meta)
        cfg = dict(seed=p.SEED, simulation_history_buffer_duration=2.0, job_name=p.CHALLENGE, run_metric=True,
                   observation={"_target_": "nuplan.TracksObservation"},
                   metric_aggregator={"avg": dict(challenge_name=p.CHALLENGE)},
                   scenario_filter=dict(scenario_tokens=tokens[::-1]),
                   planner={"planr1_il": a.planner(out, k, self.assets)})
        p.write(out / "launch/config.yaml", cfg)
        planner = a.NAMES[int(bool(k))]
        scores, runner = [], []
        common = dict(aggregator_type="weighted_average", planner_name=planner)
        for i, token in enumerate(tokens):
            frames, active = 149 + int(i < 34), 102 + int(i < 254)
            native = dict(poses=[[j, 0., 0.] for j in range(17)], times=[j*500000 for j in range(17)])
            first = dict(token=token, k=k, seed=p.SEED, checkpoint=r1_run.SHA256, frames=frames,
                         skipped=(frames-active if k else 0), gated=False, speed=2.0 if k else None,
                         native=native, executed=k, output_size=80 if k else 16)
            p.write(out / "audit" / (token + ".json"), first)
            runner.append(dict(planner_name=planner, scenario_name=token, log_name="log", succeeded=True))
            if k:
                score = 0 if 15 <= i < 24 else .746140 * 272 / 263
            else:
                score = 0 if i < 15 else .721496 * 272 / 257
            scores.append(dict(common, log_name="log", scenario=token, score=score,
                               **dict.fromkeys(metrics.METRICS.values(), 1.)))
        final = sum(row["score"] for row in scores) / len(scores)
        scores.append(dict(common, log_name=None, scenario="final_score", score=final, num_scenarios=len(tokens)))
        p.write(out / "runner_report.parquet", runner)
        p.write(out / "aggregator_metric" / (p.CHALLENGE + ".parquet"), scores)

    def archive(self):
        sig = dict(assets=self.assets, seed=p.SEED, challenge=p.CHALLENGE, method=p.METHOD, upstream=p.UPSTREAM,
                   filter_sha=a.r1_assets.sha(r1_run.FILTER), code_sha=a._source_digest())
        with contextlib.redirect_stdout(io.StringIO()):
            r1_run.run_queue(SimpleNamespace(resume=None, gpus="0"), None, None, self.parent, sig, self.filter, {})
        return r1_run.locate(self.parent, "latest")

    def test_read_only_reuse_and_fresh_planner(self):
        src = self.archive()
        # Ignore a failed smoke and a newer broken receipt instead of trusting latest.json.
        invalid = self.parent / "z_invalid"
        invalid.mkdir()
        p.write(invalid / "summary.json", {})
        p.write(self.parent / "latest.json", {"path": str(invalid)})
        before = {f:f.stat().st_mtime_ns for f in self.parent.rglob("*")}
        jobs = a.reuse(self.exp, self.cohort, self.new)
        self.assertEqual(before, {f:f.stat().st_mtime_ns for f in self.parent.rglob("*")})
        self.assertEqual(set(jobs), {0, 20})
        for k in (0, 20):
            self.assertEqual(jobs[k].parent, src)
            self.assertEqual(a.planner(jobs[k], k, self.new)["steps"], k)
            self.assertEqual(a.audit(jobs[k], self.tokens, k)["active"], 27998 if k else 0)
        self.assertEqual(a.compare(jobs[0], jobs[20], self.tokens)["count"], 272)
        self.assertEqual(a.NAMES, ("planr1_il", "planr1_il_score"))
        with self.assertRaises(ValueError):
            a.planner(self.root, 5, self.new)

    def test_reject_bad_inputs_and_tampered_results(self):
        with self.assertRaisesRegex(ValueError, "Will not rerun"):
            a.reuse(self.exp, self.cohort, self.new)
        src = self.archive()
        with self.assertRaisesRegex(ValueError, "WSD assets"):
            a.reuse(self.exp, self.cohort, dict(self.new, score_sha=[]), src)
        with self.assertRaisesRegex(ValueError, "log/token"):
            a.reuse(self.exp, dict(self.cohort, pairs=[]), self.new, src)
        jobs = a.reuse(self.exp, self.cohort, self.new, src)
        cfg = jobs[20] / "launch/config.yaml"
        saved = p.read(cfg)
        p.write(cfg, dict(saved, simulation_history_buffer_duration=1.0))
        with self.assertRaisesRegex(ValueError, "NR protocol"):
            a.reuse(self.exp, self.cohort, self.new)
        p.write(cfg, saved)
        item = jobs[20] / "audit" / (self.tokens[0] + ".json")
        row = p.read(item)
        row["native"]["poses"][1][1] += 0.1
        p.write(item, row)
        with self.assertRaisesRegex(ValueError, "first-frame"):
            a.reuse(self.exp, self.cohort, self.new)
        with self.assertRaisesRegex(ValueError, "first-frame"):
            a.compare(jobs[0], jobs[20], self.tokens)

    def test_local_checkpoint_only(self):
        with self.assertRaises(FileNotFoundError):
            a.prepare(self.root, self.root)
        checkpoint = self.root / "PlanR1_Hard_NR/checkpoints/pre-training.ckpt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "expected"):
            a.prepare(self.root, self.root)
