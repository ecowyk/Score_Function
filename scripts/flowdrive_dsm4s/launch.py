"""Train native 4 s DSM from the two saved 8 s S10-G-B4096-WSD recipes."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path.insert(0, str(CODE))
from score_function.utils.training_budget import learning_rate_at_step, training_budget

MAIN = "S10-G-b4096"
WSD = MAIN + "-wsd"
EXPERIMENT = "S10_G_flowdrive4s_b4096_wsd_20261216"
REFERENCE = f"S10_G_b4096_wsd_20261211/runs/{WSD}/score"
SAMPLES = 947912
BUDGETS = {MAIN: (1058, 244398), WSD: (150, 34650)}
TOTAL = sum(x[1] for x in BUDGETS.values())


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_fields(row, **expected):
    for key, value in expected.items():
        require(row.get(key) == value, f"Expected {key}={value!r}, found {row.get(key)!r}")


def make_configs(base, cooldown, out):
    """Use saved configs only. Neither phase loads the old T80 weights."""
    base, cooldown = copy.deepcopy((base, cooldown))
    bt, wt = base["training"], cooldown["training"]
    require(not bt.get("init_from_checkpoint"), "Base must train from scratch")
    require(base["model"] == cooldown["model"] and base["cache"] == cooldown["cache"],
            "8 s recipes disagree on model or cache")
    check_fields(base["model"], future_len=80, input_dim=4, hidden_dim=192, context_dim=192,
                 num_heads=6, parameterization="score", temporal_attention=True)
    require(base["model"].get("num_blocks", 1) == 1 and not base["model"].get("neighbor_future"),
            "Require the original single-block ego G branch")
    check_fields(bt, lr_schedule="constant_after_warmup", warmup_epochs=5,
                 lr_reference_updates_per_epoch=462, warmup_learning_rate=5e-5,
                 validate_every_epochs=2, minimum_updates=244398)
    check_fields(wt, lr_schedule="cosine_decay", warmup_epochs=0, minimum_epochs=150,
                 min_learning_rate=1e-5, minimum_updates=0, validate_every_epochs=5,
                 seed=bt["seed"] + 1000)
    require(bt["data_augmentation"] == wt["data_augmentation"], "Augmentation changed between stages")
    stages = {MAIN: base, WSD: cooldown}
    for label, cfg in stages.items():
        tr = cfg["training"]
        epochs, steps = BUDGETS[label]
        check_fields(tr, batch_size=4096, microbatch_size=512, max_epochs=epochs, sigma=0.1,
                     learning_rate=5e-4, weight_decay=0.01, gradient_clip=5.0,
                     ema_decay=0.999, ema_warmup=False, early_stopping=False)
        require(tr["data_augmentation"]["enabled"], "Official paired augmentation required")
        budget = training_budget(tr, SAMPLES)
        check_fields(budget, updates_per_epoch=231, planned_epochs=epochs,
                     planned_optimizer_updates=steps)
        for i, lr in ((0, 5e-5 if label == MAIN else 5e-4),
                      (steps - 1, 5e-4 if label == MAIN else 1e-5)):
            require(math.isclose(learning_rate_at_step(tr, i, 231, None), lr), "LR budget mismatch")
        cfg["model"]["future_len"] = 40
        cfg["output"] = cfg["paths"]["run_dir"] = str(out / "runs" / label)
    wt["init_from_checkpoint"] = str(Path(base["output"]) / "score/last.pt")
    return stages


def references(ref, out):
    from score_function.utils.config import load_config
    from score_function.utils.train_utils import file_hash
    cool = load_config(ref / "config.json")
    seed_path = Path(cool["training"]["init_from_checkpoint"])
    require(seed_path.name == "last.pt" and seed_path.parent.parent.name == MAIN,
            "Expected an S10-G-b4096 WSD reference")
    base_dir = seed_path.parent
    base = load_config(base_dir / "config.json")
    for source in (base_dir, ref):
        require(source.resolve().is_relative_to(out) is False and
                not out.is_relative_to(source.parent.resolve()), "Separate the training output and references")
    stages = make_configs(base, cool, out)
    provenance = read(ref / "provenance.json")
    return stages, dict(reference_configs={str(p): file_hash(p / "config.json") for p in (base_dir, ref)},
                        cache_sha256=provenance["cache_sha256"])


def preflight(stages, identity, gpus):
    import torch
    from score_function.utils.planner_utils import planner_identity
    from score_function.utils.train_utils import resolve_path, source_hashes
    from score_function.utils.dataset import ShardedDataset, collate_cpu
    from score_function.data_process.online_training import RawTrainingDataset, OnlineTrainingProvider
    from score_function.train_epoch import dsm_target
    from score_function.model.score_branch import build_model
    from score_function.loss import fixed_sigma_dsm_loss
    from scripts.fork_g_continuation import verify_training_cache

    cfg = stages[MAIN]
    require(torch.cuda.is_available() and torch.cuda.device_count() == len(gpus) == 8,
            f"Expected 8 available CUDA devices, got {torch.cuda.device_count()}")
    torch.set_num_threads(2)
    for key in ("devkit_dir", "planner_dir"):
        path = resolve_path(cfg, key).resolve(strict=True)
        sys.path.insert(1, str(path))
    require(planner_identity(cfg) == planner_identity(stages[WSD]), "DP sources differ between phases")
    verify_training_cache(cfg, identity["cache_sha256"])
    # Test one real augmented NPZ and two validation frames outside the workers.
    # A fresh torchrun starts each phase, so this cannot advance training RNG.
    print("Checking cached split, frozen DP identity and raw features...")
    data = ShardedDataset(cfg["cache"], "train")
    require(len(data) == SAMPLES and data.metadata["planner"] == planner_identity(cfg),
            "Unexpected split size or frozen Planner differs from cache")
    raw = RawTrainingDataset(data, cfg)
    require(raw.sha256 == identity["cache_sha256"], "Training cache differs from the reference")
    example = collate_cpu([raw[0], raw[len(raw) - 1]])
    raw.close()
    del raw, data
    val = ShardedDataset(cfg["cache"], "val")
    validation = collate_cpu([val[0], val[len(val) - 1]])
    val.close()
    del val
    torch.manual_seed(cfg["training"]["seed"])
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    provider = OnlineTrainingProvider(cfg, device)
    model = build_model(cfg, device).train()
    require(tuple(model.temporal_pos.shape) == (1, 40, 192), "Expected native position table T=40")
    batch = provider(example)
    target = dsm_target(batch["target"], model)
    require(target.shape == dsm_target(validation["target"], model).shape == (2, 40, 4),
            "Wrong train or validation horizon")
    noise = torch.randn_like(target)
    prediction = model(target + 0.1 * noise, batch["context"], batch["route"])
    loss = fixed_sigma_dsm_loss(prediction, noise, 0.1)
    loss.backward()
    require(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all()
                                       for p in model.parameters()), "Invalid 4 s smoke gradient")
    print(f"Verified native DSM [2,40,4] | position table [1,40,192] | loss={loss.item():.6f}")
    return source_hashes()


def final_ema(score, cfg, expected_cache, *, world=8, samples=SAMPLES):
    """Validate completion and export the final EMA in the shared inference format."""
    import torch
    from score_function.model.score_branch import build_model
    from score_function.utils.train_utils import atomic_write, load_tensor, source_hashes, training_signature
    tr = cfg["training"]
    budget = training_budget(tr, samples)
    epoch, step = budget["planned_epochs"], budget["planned_optimizer_updates"]
    status, info = read(score / "status.json"), read(score / "model_info.json")
    check_fields(status, state="complete", epoch=epoch, step=step)
    check_fields(info, train_samples=samples, world_size=world, global_batch=tr["batch_size"],
                 microbatch_per_rank=tr["microbatch_size"], gradient_accumulation=1,
                 updates_per_epoch=budget["updates_per_epoch"])
    state = load_tensor(score / "last.pt")
    check_fields(state, finished=True, epoch=epoch, step=step, cursor=0,
                 termination="epoch_budget_exhausted", schema_version=1, method=cfg["method"],
                 sigma_score=cfg["training"]["sigma"], training_budget=budget)
    saved = read(score / "config.json")
    require(saved == state["config"] == cfg, "Saved configuration mismatch")
    require(state["sources"] == source_hashes(), "Training code changed during this run")
    require(state["signature"] == training_signature(cfg, expected_cache, world) and
            read(score / "provenance.json")["cache_sha256"] == expected_cache, "Training input mismatch")
    require(state.get("optimizer", {}).get("state") and state.get("ema_branch"), "Incomplete last.pt")
    model = build_model(cfg, "cpu")
    for name in ("score_branch", "ema_branch"):
        model.load_state_dict(state[name], strict=True)
        require(model.future_len == 40 and model.temporal_pos.shape[1] == 40 and
                all(torch.isfinite(t).all() for t in model.parameters()), "Invalid native 4 s weights")
    row = state["history"][-1]
    check_fields(row, epoch=epoch, step=step)
    require(math.isfinite(row["val_dsm_ema"]), "Invalid final validation")
    exported = {key: state[key] for key in ("schema_version", "method", "planner", "ego_normalizer",
                                           "sigma_score", "config", "epoch", "step")}
    exported.update(score_branch=state["ema_branch"], weight_kind="ema", val_dsm=row["val_dsm_ema"],
                    criterion="final_epoch_ema_export", cache_sha256=expected_cache,
                    native_horizon_steps=40, sample_interval_s=0.1)
    path = score / "final_ema.pt"
    if not path.exists():
        atomic_write(path, exported, tensor=True)
    check = load_tensor(path)
    require(all(check.get(k) == v for k, v in exported.items() if k != "score_branch") and
            check["score_branch"].keys() == state["ema_branch"].keys() and
            all(torch.equal(v, check["score_branch"][k]) for k, v in state["ema_branch"].items()),
            f"EMA round-trip mismatch: {path}")
    print(f"Verified final EMA E{epoch} step {step}, val DSM={row['val_dsm_ema']:.8f}: {path}")
    return path


def train_stage(cfg, gpus, lock, resume):
    from score_function.utils.config import load_config
    from score_function.utils.train_utils import atomic_write
    run = Path(cfg["output"])
    config_file = run / "train_config.json"
    if config_file.exists():
        require(read(config_file) == cfg, f"Config changed in {run}")
    else:
        atomic_write(config_file, cfg)
    require(load_config(config_file) == cfg, "Configuration must load unchanged")
    score = run / "score"
    resume_stage = False
    if score.exists():
        require(resume and score.is_dir() and not score.is_symlink(), f"Unowned output: {score}")
        if (score / "last.pt").is_file():
            if (score / "status.json").is_file() and read(score / "status.json").get("state") == "complete":
                print(f"Rechecking completed stage {run.name}")
                return score
            resume_stage = True
        else:
            # An interruption before the first checkpoint is not resumable.
            # Keep all diagnostics under this new experiment.
            backup = run / ("before_first_save_" + uuid4().hex[:8])
            score.rename(backup)
            print("Preserved interrupted initialization at", backup)
    cmd = ["bash", str(CODE / "scripts/train.sh"), "--python", sys.executable, "--gpus", gpus,
           "--config", str(config_file), "--progress", "off"]
    if resume_stage:
        cmd.append("--resume")
    print(f"Starting {run.name} | resume={resume_stage} | {score}")
    subprocess.run(cmd, cwd=CODE, check=True, pass_fds=(lock.fileno(),))
    return score


def status(out):
    state_file = out / "queue.json"
    if not state_file.is_file():
        print(f"No queue in {out}")
        return False
    q = read(state_file)
    print(f"{q['state']} | {q['stage']} | {q['host']} | {out}")
    done = 0
    for name, (epochs, updates) in BUDGETS.items():
        score = out / "runs" / name / "score"
        if not (score / "status.json").exists():
            print(name, "pending")
            continue
        row = read(score / "status.json")
        done += row.get("step", 0)
        phase = row.get("phase", row["state"])
        print(f"{name}: {phase} | epoch {row.get('epoch', 0):.3f}/{epochs} | "
              f"step {row.get('step', 0)}/{updates} | train {row.get('train_dsm', '-')} | lr {row.get('lr', '-')}")
        if (score / "history.json").is_file():
            history = read(score / "history.json")
            if history:
                h = history[-1]
                print(f"  validation E{h['epoch']} | raw {h['val_dsm_raw']:.8f} | EMA {h['val_dsm_ema']:.8f}")
        if row.get("error"):
            print(row["error"])
    print(f"Total {done}/{TOTAL} ({100*done/TOTAL:.2f}%)")
    if q.get("error"):
        print(q["error"])
    if q.get("ema"):
        print("Final model", q["ema"])
    return q["state"] == "running"


def execute(args, out, ref):
    import gc
    import torch
    from score_function.utils.train_utils import atomic_write, file_hash, source_hashes
    stages, identity = references(ref, out)
    gpus = args.gpus.split(",")
    if args.check_only:
        preflight(stages, identity, gpus)
        print("Checks passed. No training started.")
        return
    plan = dict(stages=stages, identity=identity, sources=source_hashes(), world=8,
                train_samples=SAMPLES, total_steps=TOTAL, native_horizon_steps=40, sample_interval_s=0.1)
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    require(out.is_dir(), f"Missing run {out}")
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Training already active under {out}") from exc
        receipt = out / "plan.json"
        if args.resume:
            require(read(receipt) == plan, "Resume requires the original source, configs and input hashes")
        else:
            atomic_write(receipt, plan)
        record = dict(host=socket.gethostname(), pid=os.getpid(), gpus=args.gpus)
        def update(state, stage, **extra):
            atomic_write(out / "queue.json", dict(record, state=state, stage=stage, **extra))
        stage = "preflight"
        update("running", stage)
        try:
            require(preflight(stages, identity, gpus) == plan["sources"], "Preflight source change")
            gc.collect()
            torch.cuda.empty_cache()
            for stage, cfg in stages.items():
                update("running", stage)
                require(source_hashes() == plan["sources"], "Code changed before stage launch")
                score = train_stage(cfg, args.gpus, lock, args.resume)
                path = final_ema(score, cfg, identity["cache_sha256"])
            update("complete", WSD, ema=str(path), sha256=file_hash(path))
            print("Both stages complete. FlowDrive evaluation is a separate command.")
        except BaseException as exc:
            update("failed", stage, error=repr(exc))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/home/data/wyk"))
    p.add_argument("--reference-score", type=Path, help="8 s WSD score directory")
    p.add_argument("--experiment", type=Path, help="Dedicated 4 s experiment directory")
    p.add_argument("--gpus", default=os.getenv("CUDA_VISIBLE_DEVICES") or "0,1,2,3,4,5,6,7")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    parent = a.root.expanduser().resolve() / "outputs/score_aligned_1004"
    out = (a.experiment or parent / EXPERIMENT).expanduser().resolve()
    ref = (a.reference_score or parent / REFERENCE).expanduser().resolve()
    if a.status:
        while status(out) and a.watch:
            time.sleep(15)
        return
    if a.watch:
        p.error("--watch requires --status")
    ids = a.gpus.split(",")
    if len(ids) != 8 or not all(x.isdigit() for x in ids) or len(set(map(int, ids))) != 8:
        p.error("Use 8 distinct GPU indices on the training node")
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus
    if not a.resume and not a.check_only and out.exists():
        p.error(f"Output already exists. Use --resume for this experiment: {out}")
    print(f"Training host {socket.gethostname()} | GPUs {a.gpus} | experiment {out}")
    print("40 x 0.1 s | 8 x 512 | 244398 base + 34650 cosine | no automatic evaluation")
    execute(a, out, ref)


if __name__ == "__main__":
    main()
