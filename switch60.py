#!/usr/bin/env python3
"""One-time handoff for NuPlan_WSD6, in the unzipped directory next to start.sh.

Run with the existing diffusion_planner Python in the same pod. Wait for a
verified K0 or K20, then relaunch only the local controller using --resume.
Does not edit a planner, launch config, receipt, weight, or training process.
"""
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parent
SUITE = CODE / "scripts/eval1216/suite.py"
ROOT = Path(os.getenv("WSD_ROOT") or "/home/data/wyk")
DATA = Path(os.getenv("NUPLAN_DATA_ROOT") or ROOT / "dataset/nuplan")
EXP = Path(os.getenv("NUPLAN_EXP_ROOT") or DATA / "exp")
RUN = (EXP / "nuplan_wsd6_1216").resolve()
STATE = RUN / "state.json"
LOCK = RUN / ".lock"


def read(path):
    return json.loads(path.read_text())


def require(ok, reason):
    if not ok:
        raise SystemExit(reason)


def log(*items):
    print(time.strftime("%F %T"), *items, flush=True)


def proc_state(proc):
    fields = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
    return fields[0], fields[19]


def is_owner(proc):
    for fd in (proc / "fd").iterdir():
        try:
            if fd.samefile(LOCK):
                return True
        except FileNotFoundError:
            continue
    return False


def no_children(proc):
    tasks = list((proc / "task").iterdir())
    try:
        return bool(tasks) and all(not (task / "children").read_text().strip() for task in tasks)
    except FileNotFoundError:
        # Some container kernels omit CONFIG_PROC_CHILDREN. Only inspect PPIDs.
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = stat.read_bytes().rsplit(b") ", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            if int(fields[1]) == int(proc.name):
                return False
        return True


def boundary(s):
    current = s.get("current") or {}
    name, stage = current.get("name"), current.get("stage")
    if not name or not stage or current.get("action") != "launch":
        return False
    folder = RUN / name / stage
    receipt = folder / "verified.json"
    if not receipt.is_file():
        return False
    saved = read(receipt)
    return (saved["out"] == current["out"] and folder in Path(saved["out"]).parents
            and saved["meta"]["name"] == name and saved.get("result_sha")
            and saved["counts"]["frames"] > 0)


def release_probe():
    with LOCK.open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def handoff():
    s = read(STATE)
    require(s["host"] == socket.gethostname(), "Run on the current evaluation node only.")
    require(s["state"] == "running", "No running controller. Use start.sh --resume if needed.")
    pid = s["pid"]
    require(type(pid) is int and pid > 1 and pid != os.getpid(), "Bad controller PID")
    gpu = s["gpus"]
    require(len(set(gpu.split(","))) == 8, f"Expected the original eight visible GPUs, got {gpu}")
    proc = Path("/proc") / str(pid)
    status, born = proc_state(proc)
    require(status not in ("T", "t", "Z"), "Controller stopped or exited")
    argv = [os.fsdecode(x) for x in (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")]
    require(len(argv) >= 3 and argv[1] == "-u" and Path(argv[2]).resolve() == SUITE
            and (proc / "cwd").resolve() == CODE and is_owner(proc) and not release_probe(),
            "PID does not own this exact NuPlan_WSD6 queue")
    require(Path(argv[0]).is_file() and os.access(argv[0], os.X_OK), "Original interpreter unavailable")
    args = argv[3:]
    require(not any(arg in args for arg in ("--watch", "--status", "--check-only")), "Unexpected mode")
    if "--per-gpu=8" in args or ("--per-gpu" in args and args[args.index("--per-gpu")+1] == "8"):
        log("Already using --per-gpu 8. No changes.")
        return
    handle = None
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        try:
            handle = os.pidfd_open(pid)
        except OSError:
            pass

    def send(sig):
        require(proc_state(proc)[1] == born, "PID changed")
        if handle is not None:
            signal.pidfd_send_signal(handle, sig)
        else:
            os.kill(pid, sig)

    def same(snap):
        return (snap.get("pid") == pid and snap.get("state") == "running"
                and snap.get("host") == socket.gethostname() and snap.get("gpus") == gpu)

    log("ARMED", pid, "target --per-gpu 8 --max-cpus 120, maximum 60")
    last = None
    while True:
        s = read(STATE)
        if not same(s) or s.get("pairs", 0) >= 42:
            log("Queue finished, exited or changed. No signal sent.")
            return
        c = s.get("current") or {}
        if c.get("stage") != last:
            last = c.get("stage")
            log("WAIT", c.get("name"), last, "waiting for verified.json")
        if c.get("name") == "dp" and last == "val_R_K20":
            log("Final task already running, leave it in place.")
            return
        if c.get("action") != "launch":
            time.sleep(.2)
            continue
        if not boundary(s):
            # Monitor just one receipt. Keep its identity if the status advances.
            for _ in range(25):
                time.sleep(.12)
                if (RUN / c["name"] / c["stage"] / "verified.json").exists():
                    break
            require(proc_state(proc)[1] == born, "Controller exited or changed")
            if not boundary(s):
                continue

        # A verified arm is durable even when pair aggregation is still underway.
        # Freeze only the controller to remove the race with the next subprocess.
        require(is_owner(proc) and proc_state(proc)[0] not in ("T", "t", "Z"), "Controller changed")
        pending = False
        try:
            send(signal.SIGSTOP)
            for _ in range(100):
                if proc_state(proc)[0] == "T":
                    break
                time.sleep(.01)
            frozen = read(STATE)
            now = frozen.get("current") or {}
            same_out = now.get("out") == c["out"]
            not_started = (now.get("action") == "launch" and now.get("out")
                           and not Path(now["out"]).exists())
            if (proc_state(proc)[0] == "T" and same(frozen) and is_owner(proc)
                    and no_children(proc) and boundary(s) and (same_out or not_started)
                    and frozen.get("pairs", 0) < 42):
                # No nuPlan or Ray driver child. Release only this idle controller.
                send(signal.SIGTERM)
                pending = True
        finally:
            try:
                send(signal.SIGCONT)
            except ProcessLookupError:
                pass
            except FileNotFoundError:
                pass
        if pending:
            log("VERIFIED", c["name"], last, "waiting for old controller lock")
            break
        time.sleep(.1)

    for _ in range(200):
        if release_probe():
            break
        time.sleep(.1)
    else:
        raise SystemExit("Old lock still held. No second queue started.")
    require(read(STATE)["pid"] == pid, "A different queue is already taking over")
    cmd = ["bash", "start.sh", *args, "--resume", "--per-gpu", "8", "--max-cpus", "120", "--gpus", gpu]
    log("RESUME", " ".join(cmd), "->", CODE / "queue.log")
    env = dict(os.environ, WSD_PYTHON=argv[0])
    with (CODE / "queue.log").open("a") as dest:
        os.dup2(dest.fileno(), 1)
        os.dup2(dest.fileno(), 2)
    os.execvpe("bash", cmd, env)


if __name__ == "__main__":
    os.chdir(CODE)
    require(SUITE.is_file() and (CODE / "start.sh").is_file() and (CODE / "SHA256SUMS").is_file(),
            "Put switch60.py next to start.sh in the original NuPlan_WSD6 directory.")
    require(STATE.is_file() and LOCK.is_file(), f"No WSD6 state under {RUN}")
    with (RUN / ".switch60.lock").open("a") as gate:
        try:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A switch is already armed.")
        subprocess.run(["sha256sum", "--quiet", "--check", "SHA256SUMS"], check=True)
        handoff()
