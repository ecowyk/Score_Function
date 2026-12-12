"""Exercise the old relay handoff against fake procfs and checkpoint files."""
import fcntl
import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import ANY, patch

from scripts.friday_relay_1211 import switch_deep as handoff


class SwitchTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.run = self.root / "old"
        self.proc = self.root / "proc"
        self.lock = self.root / "relay.lock"
        self.last = self.run / "score/last.pt"
        self.last.parent.mkdir(parents=True)
        self.proc.mkdir()
        self.last.write_bytes(b"30")
        self.cfg = dict(output=str(self.run), training=dict(batch_size=2048),
                        model=dict(num_heads=8, hidden_dim=256, num_blocks=4))
        for f in ("score/config.json", "train_config.json"):
            (self.run / f).write_text(json.dumps(self.cfg))
        self.handle = self.lock.open("a")
        self.addCleanup(self.handle.close)
        self.patch(handoff, "RUN", self.run)
        self.patch(handoff, "LOCK", self.lock)
        self.patch(handoff, "PROC", self.proc)
        self.patch(handoff, "checkpoint", self.load)
        # Even a regression cannot signal a real PID from these tests.
        self.kill = self.patch(os, "kill")
        self.patch(os, "pidfd_open", side_effect=lambda pid: os.dup(self.handle.fileno()))
        self.send = self.patch(signal, "pidfd_send_signal")

    def patch(self, obj, name, *args, **kwargs):
        p = patch.object(obj, name, *args, create=True, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def load(self, f):
        epoch = int(f.read())
        return dict(epoch=epoch, step=epoch * 462, cursor=0, config=self.cfg,
                    optimizer=True, score_branch=True, ema_branch=True, ranks=[0] * 8)

    @staticmethod
    def stat(pid, ppid, birth):
        return f"{pid} (a)b c) S {ppid} {pid} {pid}" + " 0" * 15 + f" {birth}"

    def active(self):
        fcntl.flock(self.handle, fcntl.LOCK_EX)
        parent = self.proc / "101"
        (parent / "fd").mkdir(parents=True)
        (parent / "fd/3").symlink_to(self.lock)
        (parent / "fdinfo").mkdir()
        (parent / "fdinfo/3").write_text("lock: 1: FLOCK ADVISORY WRITE 101 0:1:12 0 EOF\n")
        (parent / "stat").write_text(self.stat(101, 1, 501))
        self.py = str(handoff.relay.ROOT / "envs/diffusion_planner/bin/python")
        (parent / "cmdline").write_text("\0".join([
            self.py, "-u", "/repo/scripts/friday_relay_1211/relay.py", "--gpus", "0,1,2,3,4,5,6,7"]))
        child = self.proc / "102"
        child.mkdir()
        (child / "stat").write_text(self.stat(102, 101, 502))
        (child / "cmdline").write_text("\0".join([
            self.py, "-u", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            "--nproc_per_node=8", "/repo/train_score_branch.py", "--config",
            str(self.run / "train_config.json"), "--root", str(handoff.relay.ROOT), "--progress", "off"]))
        return parent, child

    def drain(self, *_):
        (self.proc / "102/cmdline").write_text("")
        fcntl.flock(self.handle, fcntl.LOCK_UN)

    def backups(self):
        return sorted(self.run.glob("backup_1212/*.pt"))

    def test_check_neither_writes_nor_signals(self):
        self.active()
        handoff.switch(False)
        self.assertFalse((self.run / "backup_1212").exists())
        self.kill.assert_not_called()
        self.send.assert_not_called()

    def test_advanced_checkpoint_and_repeated_switch(self):
        self.active()

        def finish(fd, sig):
            self.assertEqual(self.backups()[0].read_bytes(), b"30")
            self.assertFalse(self.backups()[0].samefile(self.last))
            self.last.write_bytes(b"31")
            self.drain()

        self.send.side_effect = finish
        handoff.switch(True)
        handoff.switch(True)
        self.send.assert_called_once_with(ANY, signal.SIGTERM)
        receipt = json.loads((self.run / "backup_1212/stopped.json").read_text())
        self.assertEqual(receipt["epoch"], 31)
        self.assertEqual(receipt["backup"], str(self.backups()[-1]))
        self.kill.assert_not_called()
        self.assertEqual([x.read_bytes() for x in self.backups()], [b"30", b"31"])
        self.assertEqual(self.last.read_bytes(), b"31")

    def test_other_relay_wrong_lock_wrong_command_or_invalid_checkpoint(self):
        parent, child = self.active()
        for file, bad in (
            (child / "cmdline", "other_training"),
            (child / "cmdline", (child / "cmdline").read_text() + "\0--set\0x=1"),
            (parent / "cmdline", "other_relay"),
            (parent / "fdinfo/3", "flags: 1"),
            (self.last, "29"),
        ):
            with self.subTest(file=file):
                original = file.read_text()
                file.write_text(bad)
                with self.assertRaises((RuntimeError, ValueError)):
                    handoff.switch(True)
                file.write_text(original)
        self.kill.assert_not_called()
        self.send.assert_not_called()

    def test_pid_reused_while_backup_in_progress(self):
        parent, _ = self.active()
        self.patch(os, "pidfd_open", side_effect=OSError(38, "not implemented"))
        with patch.object(handoff, "preserve", side_effect=lambda _: (parent / "stat").write_text(
                self.stat(101, 1, 502))):
            with self.assertRaisesRegex(RuntimeError, "changed"):
                handoff.switch(True)
        self.kill.assert_not_called()
        self.send.assert_not_called()

    def test_worker_surviving_relay_blocks_restart(self):
        self.active()
        worker = self.proc / "103"
        worker.mkdir()
        (worker / "stat").write_text(self.stat(103, 102, 503))
        (worker / "cmdline").write_text("python\0train_score_branch.py\0--config\0" +
                                        str(self.run / "train_config.json"))
        self.send.side_effect = self.drain
        with patch.object(handoff.time, "monotonic", side_effect=[0, 121]):
            with self.assertRaisesRegex(RuntimeError, "remain"):
                handoff.switch(True)
        self.assertFalse((self.run / "backup_1212/stopped.json").exists())

    def test_orphaned_worker_blocks_restart(self):
        worker = self.proc / "103"
        worker.mkdir()
        (worker / "cmdline").write_text("python\0train_score_branch.py\0--config\0" +
                                        str(self.run / "train_config.json"))
        with self.assertRaisesRegex(RuntimeError, "torchrun"):
            handoff.switch(True)
        self.kill.assert_not_called()
        self.send.assert_not_called()
