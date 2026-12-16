"""Fixed seven-planner pairing protocol. Import no native model in the controller."""
from __future__ import annotations

from pathlib import Path
import csv
import hashlib
import json
import os
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
R1 = HERE.parent / "planr1_hard"
FD = HERE.parent / "flowdrive_matrix"
sys.path[:0] = list(map(str, [HERE, R1, FD, CODE]))
import r1_run
from r1_protocol import SEED, METHOD, budget, read, require, write
from r1_assets import sha
from fd_cohorts import SPLITS
import fd_metrics as metrics
from fd_metrics import CHALLENGE
import transfer
import dp_adapter
import r1_adapter

FAMILIES = ("planr1", "urban", "plantf", "pdm", "pluto", "gameformer", "dp")
CELLS = tuple(f"{s}_{m}" for s in ("hard", "random", "val") for m in ("NR", "R"))
ENVS = dict(urban="urbandriver", pdm="urbandriver", plantf="plantf", pluto="pluto")
SPECIAL = {"planr1": r1_adapter, "dp": dp_adapter}
R1_PAIR = ("planr1", "hard_NR")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def train_guard(root):
    exp = root / "outputs/score_aligned_1004/S10_G_flowdrive4s_b4096_wsd_20261216"
    for p in (exp / "queue.json", exp / "flowdrive_k20/state.json"):
        if p.is_file():
            q = read(p)
            require(q.get("state") != "running" or q.get("host") != socket.gethostname(),
                    f"FlowDrive training/evaluation on this host: {p}. Use a different node.")


def database(key, cohort, test):
    if not key.startswith("val_"):
        return test
    data = Path(os.environ["NUPLAN_DATA_ROOT"]) / "nuplan-v1.1"
    candidates = [Path(cohort["data_root"])] if cohort["data_root"] else []
    candidates.extend(data / sub for sub in ("trainval", "splits/trainval", "splits/val", "val"))
    for folder in candidates:
        if folder.is_dir() and next(folder.rglob("*.db"), None):
            return folder.resolve()
    raise FileNotFoundError(f"Val14 database missing: {candidates}")


def score_spec(score_dir):
    cfg = (score_dir / "config.json").resolve(strict=True)
    weights = (score_dir / "final_ema.pt").resolve(strict=True)
    return dict(config=str(cfg), weights=str(weights), score_sha=[sha(cfg), sha(weights)])


def source_identity():
    folders = [HERE, FD, R1, CODE / "scripts/gameformer_raw_k0", CODE / "score_function",
               CODE / "urban_driver_score", CODE / "native_planner_score", CODE / "pluto_score"]
    return digest({str(p.relative_to(CODE)): sha(p) for d in folders for p in d.rglob("*.py")
                   if not p.name.startswith("test_")})


def variant(name, overrides, root, score_dir, dp):
    opt = overrides.get(name, {})
    exe = Path(opt.get("python") or root / "envs" / ENVS.get(name, "diffusion_planner") / "bin/python")
    require(exe.is_absolute() and exe.is_file(), f"Missing interpreter {exe}")
    assets, paths, cwd = {}, [], CODE
    if name == "planr1":
        paths = sorted((root / "PlanR1_Hard_NR/.r1_deps").glob("py*"))
    elif name in transfer.SHAPES:
        if name == "gameformer":
            import gameformer as adapter
        else:
            import legacy as adapter
        assets = adapter.prepare(name, root, opt)
        assets["score"] = score_spec(score_dir)
        paths = list(map(Path, assets["paths"]))
        if name != "gameformer":
            cwd = paths[0]
    include = [HERE, R1, FD, CODE] + paths + [dp, Path(os.environ["NUPLAN_DEVKIT_ROOT"])]
    return dict(name=name, python=str(exe), paths=list(map(str, include)), cwd=str(cwd), assets=assets)


def invoke(v, **request):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(v["paths"]), PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", PLANR1_OFFLINE="1", PYTHONNOUSERSITE="1",
               CUDA_VISIBLE_DEVICES=request["gpus"])
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR",
                "MASTER_PORT", "GROUP_RANK", "ROLE_RANK", "RAY_ADDRESS", "NUPLAN_HYDRA_CONFIG_PATH"):
        env.pop(key, None)
    subprocess.run([v["python"], "-u", str(HERE / "node.py")], cwd=v["cwd"], env=env,
                   input=json.dumps(request), text=True, check=True)


def method(name):
    return dict(METHOD, min_speed_mps=0.0 if name == "dp" else 1.5)


def names(name):
    return SPECIAL[name].NAMES if name in SPECIAL else transfer.names(name)


def planner(name, out, k, assets):
    if name in SPECIAL:
        return SPECIAL[name].planner(out, k, assets)
    return transfer.planner(name, out, k, assets)


def smoke_cell(cohort):
    log, token = cohort["pairs"][0]
    return dict(cohort, pairs=[[log, token]], filter=dict(cohort["filter"], log_names=[log],
                                                        scenario_tokens=[token]))


def make_job(base, v, key, cohort, k, out, smoke):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    entry = Path(base["entry"])
    database = base["database"][key]
    budget, name = v["resources"], v["name"]
    split, mode = key.split("_")
    challenge = CHALLENGE[mode]
    builder = "nuplan" if split == "val" else "nuplan_challenge"
    worker = "sequential" if smoke else "ray_distributed"
    with initialize_config_dir(config_dir=str(entry.parent / "config/simulation")):
        cfg = compose(config_name="default_simulation", overrides=[
            f"+simulation={challenge}", f"scenario_builder={builder}", f"worker={worker}"])
        cfg.output_dir = str(out)
        cfg.seed = SEED
        cfg.simulation_history_buffer_duration = v["assets"].get("history", 2.0)
        cfg.scenario_builder.data_root = str(database)
        cfg.scenario_builder.max_workers = 1 if smoke else budget["builder"]
        if not smoke:
            cfg.worker.threads_per_node = budget["threads"]
        job = OmegaConf.to_container(cfg, resolve=True)
    target = {"NR": ".TracksObservation", "R": ".IDMAgents"}[mode]
    require(challenge in out.parts and job["job_name"] == challenge and job["observation"]["_target_"].endswith(target)
            and [a.get("challenge_name") for a in job["metric_aggregator"].values()] == [challenge],
            f"Incorrect closed-loop challenge: {key}")
    job.update(scenario_filter=cohort["filter"], planner={name: planner(name, out, k, v["assets"])},
               number_of_gpus_allocated_per_simulation=1.0 if smoke else budget["gpu"],
               number_of_cpus_allocated_per_simulation=1 if smoke else 2,
               run_metric=True, exit_on_failure=True, distributed_mode="SINGLE_NODE",
               disable_callback_parallelization=True, max_callback_workers=2,
               hydra={"run": {"dir": "${output_dir}"}, "output_subdir": "${output_dir}/code/hydra"})
    return job


def location(folder, key):
    split, mode = key.split("_")
    return folder / uuid4().hex[:12] / CHALLENGE[mode] / SPLITS[split][0]


def preflight(a, base, name, overrides):
    score_dir = Path(base["score"]["config"]).parent
    v = variant(name, overrides, a.root, score_dir, Path(base["dp"]))
    with TemporaryDirectory() as temp:
        result = Path(temp) / "checked.json"
        invoke(v, op="check", name=name, root=str(a.root), score_dir=str(score_dir), assets=v["assets"],
               check_only=a.check_only, gpus="" if a.check_only else a.gpus, result=str(result))
        v["assets"] = read(result)
    active_score = v["assets"] if name in SPECIAL else v["assets"]["score"]
    require(all(active_score[field] == value for field, value in base["score"].items()), "WSD mismatch")
    v["signature"] = digest(dict(plan=digest(base), runtime=v, method=method(name)))
    loaders = a.r1_per_gpu if name == "planr1" else a.per_gpu
    v["resources"] = budget(len(a.gpus.split(",")), loaders, r1_run.cpu_cap(a.max_cpus))
    if name == "planr1":
        v["reuse"] = r1_adapter.reuse(Path(base["exp"]), base["cohorts"]["hard_NR"], v["assets"], a.r1_run)
        print("Verified historical Plan-R1 IL Hard NR 72.1496 -> 74.6140", v["reuse"][0].parent)
    for key in CELLS:
        for k in (0, 20):
            make_job(base, v, key, base["cohorts"][key], k, location(a.run_dir, key), False)
    print("READY", name, v["resources"], "min_speed_mps", method(name)["min_speed_mps"], flush=True)
    return v


def evaluate(out, v, mode, cohort, k):
    name = v["name"]
    tokens = cohort["filter"]["scenario_tokens"]
    result = metrics.evaluate(out, mode, tokens, names(name)[int(bool(k))], allowed=names(name))
    require(result["pairs"] == cohort["pairs"], f"Unexpected scenario identities: {out}")
    if name in SPECIAL:
        stats = SPECIAL[name].audit(out, tokens, k)
    else:
        stats = transfer.audit_rows(out, tokens, k, name, v["assets"])[1]
    return result, stats


def one_arm(a, base, v, key, k, smoke, progress):
    name, mode = v["name"], key.split("_")[1]
    cohort = base["cohorts"][key]
    if smoke:
        cohort = smoke_cell(cohort)
    label = ("smoke_" if smoke else "") + f"{key}_K{k}"
    folder = a.run_dir / name / label
    receipt = folder / "verified.json"
    count = len(cohort["pairs"])
    meta = dict(signature=v["signature"], name=name, key=key, k=k, smoke=smoke,
                seed=SEED, method=method(name), cohort_sha=digest(cohort["pairs"]))
    old = (name, key) == R1_PAIR and not smoke
    if old:
        out = v["reuse"][k]
        action = "import"
    elif receipt.is_file():
        saved = read(receipt)
        out = Path(saved["out"])
        require(saved["meta"] == meta and folder in out.parents and out.is_dir(),
                f"{receipt}: incompatible protocol or missing run")
        action = "recheck"
    else:
        out = location(folder, key)
        action = "launch"
    print(action, name, label, count, out / "console.log", flush=True)
    progress(name=name, stage=label, action=action, out=str(out), n=count)
    if action == "launch":
        train_guard(a.root)
        job = make_job(base, v, key, cohort, k, out, smoke)
        invoke(v, op="run", entry=base["entry"], out=str(out), job=job, meta=meta,
               gpus=a.gpus.split(",")[0] if smoke else a.gpus)
    if not old:
        recorded = read(out / "protocol.json")
        require(all(recorded.get(f) == x for f, x in meta.items()), f"Wrong protocol in {out}")
        cfg_sha = sha(out / "launch/config.yaml")
        if action == "recheck":
            require(saved["launch_sha"] == cfg_sha, f"{out}: modified Hydra launch")
    result, stats = evaluate(out, v, mode, cohort, k)
    if action == "launch":
        write(receipt, dict(out=str(out), meta=meta, launch_sha=cfg_sha, result_sha=digest(result),
                            counts=stats))
    elif action == "recheck":
        require(saved["result_sha"] == digest(result) and saved["counts"] == stats, f"Result drift in {out}")
    print(f"{name} {label} {result['score']:.4f} n={count} active={stats['active']}/{stats['frames']}", flush=True)
    return out, result, stats


def one_pair(a, base, v, key, smoke, progress):
    name = v["name"]
    jobs = [one_arm(a, base, v, key, k, smoke, progress) for k in (0, 20)]
    (zero, left, stats0), (twenty, right, stats20) = jobs
    tokens = [t for _, t in left["pairs"]]
    require(stats0["frames"] == stats20["frames"], f"{key}: unequal frame counts")
    if name in SPECIAL:
        first = SPECIAL[name].compare(zero, twenty, tokens)
    else:
        first = transfer.compare(zero, twenty, tokens, name, v["assets"])
    tag = ("smoke_" if smoke else "") + key
    dst = a.run_dir / "pairs" / name / (tag + ".csv")
    row = metrics.paired(left, right, dst, planners=names(name))
    row.update(planner=name, cell=key, n=len(tokens), failures=0, gate_mps=method(name)["min_speed_mps"],
               reused=(name, key) == R1_PAIR and not smoke, seed=SEED, k0_path=str(zero), k20_path=str(twenty),
               first_frame=first, k0_metrics=left["submetrics"], k20_metrics=right["submetrics"], **stats20)
    print(f"{name} {tag} K0 {row['k0']:.4f} K20 {row['k20']:.4f} delta {row['delta']:+.4f}"
          f" new_zero {row['new_zero']} rescued_zero {row['rescued_zero']}", flush=True)
    write(dst.with_suffix(".json"), row)
    return row


def summary(folder, rows):
    fields = "planner cell n seed gate_mps k0 k20 delta new_zero rescued_zero improved worse tied failures active frames skipped reused k0_path k20_path".split()
    temp = folder / ".summary.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(folder / "summary.csv")
    write(folder / "summary.json", rows)
