#!/usr/bin/env python3
"""Isolated, resumable nuPlan evaluations. No calls to training or legacy queues."""
from __future__ import annotations

import argparse
import fcntl
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from omegaconf import OmegaConf

from scripts.ablation_1214 import frames, preflight, report
from scripts.ablation_1214 import protocol as p
from scripts.friday_relay_1211 import relay

ROOTS = {
    "sweep": relay.EXP / "b4096_wsd_vmin_sweep_1214",
    "native": relay.EXP / "dp_native_score_ablation_1214",
}
PREVIOUS = relay.EXP / "b4096_wsd_multiseed_1212/status.json"
DP = "dp_hard_NR"


@dataclass(frozen=True)
class Job:
    key: str
    variant: str
    vmin: float | None

    def folder(self, out):
        gate = "base" if self.vmin is None else f"vmin_{self.vmin}"
        return out / "cells" / gate / self.key / self.variant


def jobs(task, vmins):
    if task == "sweep":
        return [Job(key, "ours", v) for v in vmins if v != 1.5 for key in p.CELLS]
    return [Job(DP, "k0", None)] + [Job(DP, mode, v) for v in vmins for mode in report.VARIANTS]


def thresholds(value):
    try:
        values = [float(x) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use a comma-separated list of speeds") from exc
    if (len(set(values)) != len(values) or
            not all(math.isfinite(v) and 0 <= v <= 3.4e38 for v in values)):
        raise argparse.ArgumentTypeError("Use distinct, finite, nonnegative thresholds in m/s")
    return [v or 0.0 for v in values]


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("sweep", "native", "all"))
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--vmins", type=thresholds, default="0.0,3.0", help="Sweep only, 1.5 is archived")
    parser.add_argument("--min-speed-mps", type=thresholds, default="1.5,0.0", help="Native, one speed or CSV")
    parser.add_argument("--no-wait", action="store_true", help="Start without waiting for 60/60 five-seed pairs")
    parser.add_argument("--check-only", action="store_true", help="Read-only CPU validation")
    args = parser.parse_args(argv)
    args.gpus = args.gpus.split(",")
    if (len(set(args.gpus)) != len(args.gpus)
            or any(not re.fullmatch(r"0|[1-9][0-9]*", i) for i in args.gpus)):
        parser.error("Expected distinct physical GPU indices")
    return args


def wait_for_previous():
    """Inspect one published snapshot. Never open, create or acquire an old lock."""
    while True:
        snapshot = p.read(PREVIOUS) if PREVIOUS.is_file() else {}
        if snapshot.get("state") == "complete" and snapshot.get("pairs") == 60:
            print("[PREVIOUS] Multi-seed complete, 60/60.", flush=True)
            return
        print(f"[WAIT] multi-seed {snapshot.get('state', 'no status')} "
              f"{snapshot.get('pairs', '?')}/60. Polling in 60s.", flush=True)
        time.sleep(60)


def check_devices(ids):
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    if set(ids) - {line.split(",")[0].strip() for line in listing.splitlines()}:
        raise RuntimeError(f"GPU indices unavailable: {ids}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(ids))
    subprocess.run([sys.executable, "-c",
                    "import torch,sys; sys.exit(0 if torch.cuda.is_available() and "
                    f"torch.cuda.device_count() == {len(ids)} else 'CUDA visibility mismatch')"],
                   env=env, check=True)


def lock_queue(stack, out):
    if out.is_symlink():
        raise ValueError(f"Refusing linked queue: {out}")
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out / "queue.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    lock = stack.enter_context(os.fdopen(fd, "r+"))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"Already running: {out}") from None
    return lock


def simulate(cell, cfg, run, ids, lock):
    """Spawn only nuPlan's simulation entry, in the same environment used by Friday."""
    py, env, cwd, entry = preflight.runtime(cell, ids)
    p.output_paths_safe(cfg, run)
    launch = run / "launch"
    launch.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(OmegaConf.create(cfg), launch / "config.yaml")
    cmd = [str(py), "-u", str(entry), "--config-path", str(launch), "--config-name", "config"]
    log = run / "console.log"
    print(f"[RUN] {cell.key}  tail -f {log}", flush=True)
    with log.open("x") as stream:
        child = subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True,
                                 stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
        try:
            rc = child.wait()
        except BaseException:
            # Only this newly created simulation group. Never select other jobs by name or GPU.
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            raise
    if rc:
        raise RuntimeError(f"Simulation exited {rc}, see {log}")


def anchors(cells):
    rows = []
    for key, cell in cells.items():
        n = len(cell.keys)
        for variant, gate, path in (("k0", None, cell.ref), ("ours", 1.5, cell.wsd)):
            if variant == "ours" and cell.native:
                audit = frames.archived_flow(path, n)
            else:
                audit = dict(scope="disabled" if variant == "k0" else "unavailable",
                             frames=None, skipped=None, skip_rate=None, ego_xy_m=None,
                             neighbor_xy_m=None, valid_neighbors=None)
            rows.append(dict(key=key, variant=variant, vmin=gate, run=str(path), n=n,
                             metrics=report.metrics(cell.ref, path, n), audit=audit))
    return rows


class Queue:
    def __init__(self, task, vmins, ids, cells, hashes, schedule):
        self.task, self.ids, self.out = task, ids, ROOTS[task]
        self.paired = task == "native"
        self.cells = {DP: cells[DP]} if self.paired else cells
        self.schedule = schedule if self.paired else None
        self.protocol = preflight.manifest(task, self.cells, hashes, self.schedule)
        self.identity = preflight.digest(self.protocol)
        self.vmins = list(vmins)
        self.requested = jobs(task, vmins)
        self.verified = {}
        self.baseline = [] if self.paired else anchors(self.cells)

    def status(self, state, **kwargs):
        relay.atomic_json(self.out / "status.json", dict(
            task=self.task, state=state, hostname=socket.gethostname(), pid=os.getpid(),
            updated=time.time(), gpus=self.ids, completed=sum(j in self.verified for j in self.requested),
            total=len(self.requested), **kwargs))

    def check(self):
        """Re-validate raw official files and audits, not just the presence of done.json."""
        protocol_file = self.out / "protocol.json"
        p.require(not self.out.is_symlink(), "Refusing a symlinked output root")
        if protocol_file.exists():
            stored = p.read(protocol_file)
            previous = stored.pop("thresholds_mps")
            p.require(stored == self.protocol, f"Frozen experiment changed: {protocol_file}")
            self.vmins = list(dict.fromkeys([*previous, *self.vmins]))
        elif (self.out / "cells").exists():
            raise ValueError(f"Missing protocol in existing queue: {self.out}")
        for job in jobs(self.task, self.vmins):
            folder = job.folder(self.out)
            p.require(folder.resolve() == folder, f"Refusing symlink in job path {folder}")
            done = folder / "done.json"
            if done.exists():
                receipt = p.read(done)
                row = receipt["row"]
                run = Path(row["run"]).resolve(strict=True)
                p.require(receipt.get("state") == "complete"
                          and receipt.get("protocol_sha256") == self.identity
                          and run.name == "simulation" and run.parent.parent == folder
                          and re.fullmatch("attempt_[a-f0-9]{32}", run.parent.name),
                          f"Stale or misplaced receipt: {done}")
                actual = self.inspect(job, run)
                p.require(actual == row, f"Changed result or audit: {done}")
                self.verified[job] = actual
            else:
                self.config(job, folder / "preview" / "simulation")
        pending = len(self.pending())
        print(f"[CHECKED] {self.task}: {len(self.requested)-pending}/{len(self.requested)} "
              f"verified, {pending} simulations left", flush=True)

    def config(self, job, run):
        return p.build(self.cells[job.key], job.vmin, job.variant, run, len(self.ids),
                       paired_check=self.paired)

    def inspect(self, job, run):
        cell = self.cells[job.key]
        n = len(cell.keys)
        score = p.validate(cell, job.vmin, job.variant, run, len(self.ids), paired_check=self.paired)
        audit = frames.aggregate(run, n, job.variant, job.vmin, paired_check=self.paired)
        ref = cell.ref
        if self.paired:
            p.require(audit["schedule"] == self.schedule, f"Runtime schedule differs: {run}")
            if job.variant == "k0":
                ref = run
            else:
                base = self.verified.get(Job(DP, "k0", None))
                p.require(base is not None, "Missing matched K0 receipt")
                p.require(audit["first_samples_sha256"] == base["audit"]["first_samples_sha256"],
                          f"First-frame DP sample or neighbor mask mismatch: {run}")
                ref = Path(base["run"])
        metrics = report.metrics(ref, run, n)
        p.require(p.same_score(metrics["score"], score), f"Changed official score: {run}")
        return dict(key=job.key, variant=job.variant, vmin=job.vmin,
                    run=str(run), n=n, metrics=metrics, audit=audit)

    def pending(self):
        return [j for j in self.requested if j not in self.verified]

    def publish(self):
        report.write_report(self.out, self.task, self.baseline + list(self.verified.values()), self.vmins)

    def initialize(self):
        relay.atomic_json(self.out / "protocol.json", dict(self.protocol, thresholds_mps=self.vmins))
        self.publish()
        self.status("waiting" if self.pending() else "complete")

    def execute(self, lock):
        for job in self.pending():
            cell = self.cells[job.key]
            folder = job.folder(self.out)
            run = folder / ("attempt_" + uuid4().hex) / "simulation"
            p.require(run.resolve() == run, f"Output relocation: {run}")
            self.status("running", key=job.key, variant=job.variant, vmin=job.vmin, run=str(run))
            preflight.verify_assets(self.protocol, cell)
            cfg = self.config(job, run)
            simulate(cell, cfg, run, self.ids, lock)
            row = self.inspect(job, run)
            preflight.verify_assets(self.protocol, cell)
            relay.atomic_json(folder / "done.json", dict(
                state="complete", protocol_sha256=self.identity, row=row))
            self.verified[job] = row
            self.publish()
            print(f"[DONE] {job} score={row['metrics']['score']:.4f} "
                  f"delta={row['metrics']['delta']:+.4f} skip={row['audit']['skip_rate']:.2%}", flush=True)
        self.status("complete")
        print(f"[COMPLETE] {self.out / 'SUMMARY.md'}", flush=True)


def main(argv=None):
    args = parse(argv)
    tasks = list(ROOTS) if args.task == "all" else [args.task]

    def stop(sig, frame):
        raise KeyboardInterrupt(f"Received {sig}")

    with ExitStack() as stack:
        stack.callback(signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, stop))
        locks = {} if args.check_only else {t: lock_queue(stack, ROOTS[t]) for t in tasks}
        prepared = preflight.prepare(tasks, args.gpus)
        queues = [Queue(t, args.vmins if t == "sweep" else args.min_speed_mps,
                        args.gpus, *prepared) for t in tasks]
        for queue in queues:
            queue.check()
        if args.check_only:
            print("[CHECK-ONLY] OK. No GPU launch, no queue writes.")
            return
        for queue in queues:
            queue.initialize()
        pending = [q for q in queues if q.pending()]
        if not pending:
            print("[COMPLETE] All requested evaluations already verified.")
            return
        active = None
        try:
            if not args.no_wait:
                wait_for_previous()
            check_devices(args.gpus)
            print(f"[READY] {socket.gethostname()} GPUs={','.join(args.gpus)}", flush=True)
            for active in pending:
                active.execute(locks[active.task])
        except (Exception, KeyboardInterrupt) as exc:
            for q in pending:
                if active is None or q is active:
                    q.status("failed", reason=repr(exc))
                elif q.pending():
                    q.status("paused", reason=repr(exc))
            raise


if __name__ == "__main__":
    main()
