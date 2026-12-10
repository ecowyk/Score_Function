"""Exercise the server orchestrator's terminal summary and log as a pair."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.friday_relay_1211 import relay


class OrchestratorHandoffTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.summary = self.root / "SUMMARY.json"
        self.log = self.root / "orchestrator.log"
        self.scores = {
            f"{planner}_{split}{mode}": 73.25
            for planner in ("DP", "Flow")
            for split in ("hard", "random", "val")
            for mode in ("R", "NR")
        }

    def terminal_log(self):
        self.log.write_text("[16:40:01] Phase 1 complete\n[04:38:11] ALL DONE\n\n")

    def write_summary(self, scores):
        self.summary.write_text(json.dumps({"scores": scores}))

    def ready(self):
        ready, status = relay.orchestrator_status(self.root)
        self.assertIsInstance(status, str)
        return ready

    def test_completed_including_zero(self):
        self.scores["Flow_randomNR"] = 0.0
        self.write_summary(self.scores)
        self.terminal_log()
        self.assertTrue(self.ready())

    def test_missing_required_val_cell_even_after_marker(self):
        self.scores.pop("DP_valR")
        self.write_summary(self.scores)
        self.terminal_log()
        self.assertFalse(self.ready())

    def test_waits_for_terminal_log_even_with_all_scores(self):
        self.write_summary(self.scores)
        self.log.write_text("[16:40:01] Phase 1 complete\n")
        self.assertFalse(self.ready())

    def test_old_marker_followed_by_new_activity(self):
        self.write_summary(self.scores)
        self.terminal_log()
        with self.log.open("a") as stream:
            stream.write("[09:20:04] Starting next run\n")
        self.assertFalse(self.ready())

    def test_transient_incomplete_json(self):
        self.summary.write_text('{"scores":')
        self.terminal_log()
        self.assertFalse(self.ready())

    def test_bad_scores(self):
        for value in (True, None, -0.01, 100.01, float("nan"), float("inf")):
            with self.subTest(value=value):
                self.scores["Flow_valNR"] = value
                self.write_summary(self.scores)
                self.terminal_log()
                self.assertFalse(self.ready())
