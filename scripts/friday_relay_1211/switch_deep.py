#!/usr/bin/env python3
"""Verify and optionally stop ONLY Friday's Deep-B2048 training, keeping last.pt."""
import argparse
import errno
import fcntl
import hashlib
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.friday_relay_1211 import relay

RUN = next(s["run_root"] for s in relay.prepare_task_specs(8) if s["name"] == relay.LEGACY_DEEP).resolve()
LOCK = relay.OUT / "relay.lock"
PROC = Path("/proc")


def checkpoint(stream):
    from score_function.utils.train_utils import load_tensor

    return load_tensor(stream)


def preserve(save):
    # Training uses atomic replacement. Pin one inode through validation and copy.
    with (RUN / "score/last.pt").open("rb") as src:
        state = checkpoint(src)
        cfg = relay.read_json(RUN / "score/config.json")
        original = relay.read_json(RUN / "train_config.json")
        epoch, step = state["epoch"], state["step"]
        if (state["config"] != cfg or cfg["training"] != original["training"]
                or Path(cfg["output"]) != RUN or Path(original["output"]) != RUN
                or cfg["training"]["batch_size"] != 2048
                or any(cfg["model"][key] != value for key, value in
                       (("num_blocks", 4), ("hidden_dim", 256), ("num_heads", 8)))
                or not all(state[k] for k in ("optimizer", "score_branch", "ema_branch"))
                or len(state["ranks"]) != 8 or step < 30 * 462
                or step != epoch * 462 + state["cursor"]):
            raise ValueError("Expected a resumable Deep-B2048 checkpoint at epoch 30 or later")
        print(f"[OLD] {src.name} epoch={epoch} step={step}", flush=True)
        if not save:
            return
        dest = RUN / "backup_1212"
        dest.mkdir(exist_ok=True)
        src.seek(0)
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=dest) as tmp:
            for part in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(part)
                tmp.write(part)
            tmp.flush()
            os.fsync(tmp.fileno())
            backup = dest / f"last_e{epoch}_s{step}_{digest.hexdigest()[:16]}.pt"
            # Publish a copy atomically, never overwrite any prior backup.
            try:
                os.link(tmp.name, backup)
            except FileExistsError:
                pass
            if (os.path.samestat(os.fstat(src.fileno()), backup.stat())
                    or relay.file_hash(backup) != digest.hexdigest()):
                raise ValueError(f"Backup verification failed: {backup}")
        print(f"[BACKUP] {backup}", flush=True)
        return dict(epoch=epoch, step=step, backup=str(backup), sha256=digest.hexdigest())


def commands():
    """Exact old config in torchrun, ranks and any orphaned loader processes."""
    cfg = str(RUN / "train_config.json")
    matches = {}
    for proc in PROC.glob("[0-9]*"):
        try:
            args = os.fsdecode((proc / "cmdline").read_bytes()).rstrip("\0").split("\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        if cfg in args or "--config=" + cfg in args:
            matches[int(proc.name)] = args
    return matches


def stat(pid):
    # comm may contain spaces or ')'. Return PPID, PGID, session and starttime.
    fields = (PROC / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return tuple(int(fields[i]) for i in (1, 2, 3, 19))


def busy():
    with LOCK.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def owns_lock(pid):
    proc = PROC / str(pid)
    for fd in (proc / "fd").iterdir():
        try:
            if fd.samefile(LOCK):
                info = (proc / "fdinfo" / fd.name).read_text().splitlines()
                return any(s.startswith("lock:") and "WRITE" in s.split() for s in info)
        except FileNotFoundError:
            continue
    return False


def target():
    jobs = commands()
    if not jobs and not busy():
        return None
    leaders = [pid for pid, args in jobs.items() if "torch.distributed.run" in args]
    if len(leaders) != 1:
        raise RuntimeError(f"Not a single active Deep-B2048 torchrun. Check relay and PIDs {sorted(jobs)}")
    child = leaders[0]
    parent, group, session, start = stat(child)
    argv = os.fsdecode((PROC / str(parent) / "cmdline").read_bytes()).rstrip("\0").split("\0")
    py = str(relay.ROOT / "envs/diffusion_planner/bin/python")
    if (len(argv) < 5 or argv[1] != "-u" or Path(argv[0]).resolve() != Path(py).resolve()
            or "--gpus" not in argv
            or not argv[2].endswith("/scripts/friday_relay_1211/relay.py")
            or session != child or group != child or not busy() or not owns_lock(parent)):
        raise RuntimeError("Old torchrun is not owned by the active Friday relay")
    repo = Path(argv[2]).resolve().parents[2]
    cmd = [py, "-u", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
           "--nproc_per_node=8", str(repo / "train_score_branch.py"), "--config",
           str(RUN / "train_config.json"), "--root", str(relay.ROOT), "--progress", "off"]
    if jobs[child] not in (cmd, cmd + ["--resume"]):
        raise RuntimeError("Unexpected torchrun arguments, refusing to switch")
    for worker in jobs.keys() - {child}:
        try:
            if stat(worker)[0] not in jobs:
                raise RuntimeError(f"Unrelated process using the same training config: {worker}")
        except (FileNotFoundError, ProcessLookupError):
            continue  # A DataLoader can exit between reading cmdline and stat.
    return parent, stat(parent)[-1], child, start


def stop(identity):
    pid = identity[0]
    fd = None
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        try:
            fd = os.pidfd_open(pid)
        except OSError as exc:
            if exc.errno != errno.ENOSYS:
                raise
    try:
        # Check again AFTER backup, including both process birth times and lock.
        if target() != identity:
            raise RuntimeError("Active job changed during backup. No signal sent")
        if fd is not None:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    finally:
        if fd is not None:
            os.close(fd)

    # The relay handles its own subprocess. Torchrun workers can have independent
    # sessions. Do not start another job if any old worker outlives its parent.
    deadline = time.monotonic() + 120
    while busy() or commands():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Relay lock busy or old processes remain: {sorted(commands())}")
        time.sleep(1)


def switch(do_stop):
    identity = target()
    if identity:
        print(f"[OLD] verified Friday relay PID={identity[0]}, Deep-B2048 torchrun PID={identity[2]}")
    else:
        print("[OLD] relay idle, no Deep-B2048 training processes")
    saved = preserve(do_stop)
    if do_stop:
        if identity:
            stop(identity)
            saved = preserve(True)
        if busy() or commands():
            raise RuntimeError("Relay or Deep-B2048 is no longer idle")
        relay.atomic_json(RUN / "backup_1212/stopped.json", saved)
    print("[STOP OK] Deep-B2048 idle" if do_stop else "[CHECK OK] No changes made", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Read only, verify old job and checkpoint")
    group.add_argument("--stop", action="store_true", help="Back up, stop verified old job and wait")
    switch(parser.parse_args().stop)
