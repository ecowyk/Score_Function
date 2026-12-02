"""Run the fixed-update NAVSIM comparison with the same patched trainer as B512."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


SERVER = Path("/home/data/wyk")
EXP = SERVER / "dataset/navsim/exp"
RECIPES = Path(__file__).resolve().parents[1] / "docs/handoff/navsim_r2m"
CONFIG = RECIPES / "navsim_chainflow_b1024_e200_R2m.json"
REFERENCE_SIGNATURE = "c6129e3c6881844ee367f51b307cbfa4d881b5db1747933f54f0c054ceb50237"
WORLD = 8


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run_config(reference, recipe):
    # Carry forward any additional keys present only in the real server run.
    cfg = reference.copy()
    for key in ("epochs", "global_batch_size", "warmup_epochs", "checkpoint_start_epoch",
                "checkpoint_every_epochs", "lr_milestones"):
        cfg[key] = recipe[key]
    return cfg


def budget(cfg, samples):
    updates = samples // cfg["global_batch_size"]
    return {
        "train_samples": samples,
        "world_size": WORLD,
        "microbatch_per_rank": cfg["microbatch_size"],
        "global_batch": cfg["global_batch_size"],
        "gradient_accumulation": cfg["global_batch_size"] // (WORLD * cfg["microbatch_size"]),
        "updates_per_epoch": updates,
        "epochs": cfg["epochs"],
        "optimizer_updates": updates * cfg["epochs"],
        "warmup_updates": updates * cfg["warmup_epochs"],
        "lr_decay_updates": [updates * epoch for epoch in cfg["lr_milestones"]],
        "checkpoint_interval_updates": updates * cfg["checkpoint_every_epochs"],
        "sample_presentations": cfg["global_batch_size"] * updates * cfg["epochs"],
    }


def preflight(args, recipe):
    reference = read_json(args.reference_run / "run.json")
    require(reference.get("signature") == REFERENCE_SIGNATURE,
            f"Expected the archived B512 R2m run at {args.reference_run}")
    protocol = reference["protocol"]
    sources = protocol["source_identity"]
    require("navsim_chainflow/train.py" in sources, "Reference run is missing the trainer source hash")
    for name, digest in sources.items():
        path = args.trainer_root / "score_function" / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                f"{path} differs from the original R2m training source. Select its worktree with --trainer-root.")
    ready = read_json(args.cache_dir / "TRAINING_READY.json")
    require(ready["cache_fingerprint"] == protocol["cache_fingerprint"],
            "Condition cache differs from the B512 reference")
    require(ready["counts"] == {"train": 85109, "val": 18179}, "Unexpected train/val split")
    require(args.output != args.reference_run, "Select a separate B1024 output directory")
    cfg = run_config(reference["config"], recipe)
    # The snapshot records the shared settings. The server may also have
    # additional model or training fields, which are inherited from B512.
    for key, value in recipe.items():
        if isinstance(value, dict):
            require(all(cfg[key].get(k) == v for k, v in value.items()),
                    f"Original {key} configuration differs from the archived R2m recipe")
        else:
            require(cfg.get(key) == value, f"Original {key} differs from the archived R2m recipe")
    before = budget(reference["config"], ready["counts"]["train"])
    after = budget(cfg, ready["counts"]["train"])
    require(after["gradient_accumulation"] == 4 and after["updates_per_epoch"] == 83,
            "Expected eight ranks, microbatch 32, accumulation 4 and 83 updates/epoch")
    for key in ("optimizer_updates", "warmup_updates", "lr_decay_updates", "checkpoint_interval_updates"):
        require(before[key] == after[key], f"B512 and B1024 differ in {key}")
    return cfg, protocol["cache_fingerprint"]


def verify_completion(output, cfg, cache_fingerprint):
    run = read_json(output / "run.json")
    complete = read_json(output / "TRAINING_COMPLETE.json")
    history = read_json(output / "history.json")
    require(run["config"] == cfg and run["protocol"]["cache_fingerprint"] == cache_fingerprint,
            "The trained run differs from the requested recipe or cache")
    require(complete["signature"] == run["signature"] and complete["epochs"] == 200
            and run["updates_per_epoch"] == 83 and run["gradient_accumulation"] == 4
            and run["planned_optimizer_updates"] == 16600 and len(history) == 200
            and all(row["step"] == epoch * 83 for epoch, row in enumerate(history, start=1)),
            "Incomplete B1024 training history or budget")
    require(hashlib.sha256((output / "final_ema.pt").read_bytes()).hexdigest() == complete["final_ema_sha256"],
            "Final EMA does not match its completion receipt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "check", "train", "resume"))
    parser.add_argument("--trainer-root", type=Path, default=SERVER / "Score_Function_NAVSIM_ChainFlow_B64_E40")
    parser.add_argument("--reference-run", type=Path, default=EXP / "chainflow_score_b512_e100_R2m")
    parser.add_argument("--cache-dir", type=Path, default=Path("/cache/chainflow_score_cache_v1"))
    parser.add_argument("--output", type=Path, default=EXP / "chainflow_score_b1024_e200_R2m")
    parser.add_argument("--python", type=Path, default=SERVER / "envs/chainflow/bin/python")
    args = parser.parse_args()
    for name in ("trainer_root", "reference_run", "cache_dir", "output"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    # Preserve the interpreter path inside its environment, including any symlink.
    args.python = args.python.expanduser().absolute()
    recipe = read_json(CONFIG)
    if args.action == "plan":
        print(json.dumps(budget(recipe, 85109), indent=2))
        return
    try:
        cfg, cache_fingerprint = preflight(args, recipe)
        if args.action == "check":
            print(json.dumps(budget(cfg, 85109), indent=2))
            return
        env = os.environ.copy()
        for name, value in {"CF_CUDA_MEMORY_GB": "12", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                            "NCCL_IB_DISABLE": "1"}.items():
            env.setdefault(name, value)
        paths = [str(args.trainer_root), str(args.trainer_root / "score_function")]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        with tempfile.TemporaryDirectory(prefix="navsim-r2m-b1024-") as tmp:
            config_path = Path(tmp) / CONFIG.name
            config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            cmd = [str(args.python), "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={WORLD}",
                   "-m", "score_function.navsim_chainflow.train", "--cache-dir", str(args.cache_dir),
                   "--output", str(args.output), "--config", str(config_path),
                   "--microbatch-size", str(cfg["microbatch_size"]), "--workers", str(cfg["num_workers"])]
            if args.action == "resume":
                cmd.append("--resume")
            subprocess.run(cmd, cwd=args.trainer_root, env=env, check=True)
        verify_completion(args.output, cfg, cache_fingerprint)
        print(f"Verified 16,600 optimizer updates and {args.output / 'final_ema.pt'}")
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
