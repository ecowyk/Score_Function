import json
import sqlite3
from pathlib import Path
import tempfile
import unittest

from scripts import eval_navsim_r2m_b1024 as eval_run
from scripts import run_navsim_r2m_b1024 as training


class TestPairedEvaluation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.path = self.out / "saved.jsonl"

    def row(self, token):
        poses = [[i + 1.e-11, 0., 0.] for i in range(8)]
        return {"token": token, "log": "log", "metrics": {"0": {"score": .91}},
                "trajectories": {"0": poses, "20": [[100, 0, 0]] * 8}}

    def test_keeps_only_original_start_and_precision(self):
        row = self.row("a")
        self.path.write_text(json.dumps(row) + "\n")
        records, hashes = eval_run.strong_starts(self.path, {"a"}, "strong")
        self.assertEqual(records["a"]["poses"], row["trajectories"]["0"])
        self.assertEqual(records["a"]["dtype"], "float64")
        self.assertEqual(hashes[str(self.path)], eval_run.file_hash(self.path))
        row["trajectory_dtype"] = "float32"
        self.path.write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "precision"):
            eval_run.strong_starts(self.path, {"a"}, "strong")

    def test_refuses_duplicate_and_missing_starts(self):
        line = json.dumps(self.row("a")) + "\n"
        self.path.write_text(line)
        with self.assertRaisesRegex(ValueError, "1/2"):
            eval_run.strong_starts(self.path, {"a", "b"}, "strong")
        self.path.write_text(line * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            eval_run.strong_starts(self.path, {"a", "b"}, "strong")

    def test_final_ema_matches_recipe_and_receipt(self):
        cfg = training.read_json(training.CONFIG)
        cfg["model"]["server_only"] = True
        final = self.out / "final_ema.pt"
        final.write_bytes(b"snapshot")
        digest = eval_run.file_hash(final)
        run = {"config": cfg, "signature": "trained", "global_batch": 1024, "updates_per_epoch": 83,
               "planned_optimizer_updates": 16600, "protocol": {"cache_fingerprint":
                   "e368b246ad46eb8bb3003711cf20dd9cca82e34a1249e4cc20eedc5b8d2ee878"}}
        (self.out / "run.json").write_text(json.dumps(run))
        (self.out / "TRAINING_COMPLETE.json").write_text(json.dumps(
            {"signature": "trained", "epochs": 200, "final_ema_sha256": digest}))
        self.assertEqual(eval_run.verified_checkpoint(self.out), (final, digest))
        final.write_bytes(b"other weights")
        with self.assertRaisesRegex(ValueError, "final EMA"):
            eval_run.verified_checkpoint(self.out)

    def test_summary_on_exact_same_tokens(self):
        tokens = ["a", "b"]
        for index, token in enumerate(tokens):
            row = {name: {"k0": {"score": k0/100}, "k20": {"score": (k20+0.125)/100}}
                   for name, (k0, k20) in eval_run.B512.items()}
            with sqlite3.connect(self.out / f"shard-{index}.sqlite") as db:
                db.execute("CREATE TABLE scenes(token TEXT PRIMARY KEY, results TEXT NOT NULL)")
                db.execute("INSERT INTO scenes VALUES (?,?)", (token, json.dumps(row)))
        summary = eval_run.summarize(self.out, tokens, 2)
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["planners"]["DiffusionDrive"]["delta_vs_b512_k20"], .125)
        self.assertAlmostEqual(summary["planners"]["SimWAM-IL"]["delta_vs_k0"], .125 - .3159)
        with self.assertRaisesRegex(ValueError, "missing"):
            eval_run.summarize(self.out, tokens + ["c"], 2)


if __name__ == "__main__":
    unittest.main()
