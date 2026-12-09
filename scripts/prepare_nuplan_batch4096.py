#!/usr/bin/env python3
"""Prepare a fresh S10-G batch4096 run from its actual completed batch2048 run."""

import argparse
import copy
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "sigma_prepare_helpers", CODE / "scripts/prepare_g_sigma_trials.py"
)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
read, write, digest, sources = helpers.read, helpers.write, helpers.digest, helpers.sources

EXPECTED = dict(
    train_samples=947912, global_batch=4096, microbatch_per_rank=512,
    gradient_accumulation=1, updates_per_epoch=231, epochs=1058,
    optimizer_updates=244398,
)
CHANGES = dict(
    batch_size=4096, microbatch_size=512, minimum_updates=244398,
    max_epochs=1058, validate_every_epochs=2, lr_reference_updates_per_epoch=462,
)


def budget_module(path):
    spec = importlib.util.spec_from_file_location("budget_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ALLOWED_SIGMAS = (0.05, 0.1)


def sigma_tag(sigma):
    if abs(float(sigma) - 0.1) <= 1e-12:
        return "S10-G"
    if abs(float(sigma) - 0.05) <= 1e-12:
        return "S05-G"
    raise ValueError(f"Unsupported fixed sigma: {sigma!r}; expected one of {ALLOWED_SIGMAS}")


def validate_reference(config, info, status, source_run):
    cfg, model = config["training"], config["model"]
    if cfg.get("sigma") not in ALLOWED_SIGMAS:
        raise ValueError(f"Expected source training.sigma in {ALLOWED_SIGMAS}, got {cfg.get('sigma')!r}")
    required = dict(
        batch_size=2048, microbatch_size=256,
        learning_rate=5e-4, warmup_learning_rate=5e-5, warmup_epochs=5,
        ema_decay=0.999, weight_decay=0.01, gradient_clip=5.0,
        lr_schedule="constant_after_warmup", early_stopping=False,
        validate_every_epochs=1,
    )
    for key, value in required.items():
        if cfg.get(key) != value:
            raise ValueError(f"Expected actual reference training.{key}={value}, got {cfg.get(key)!r}")
    if (
        model.get("architecture") != "temporal_score_function"
        or model.get("parameterization", "score") != "score"
        or not model.get("temporal_attention")
        or model.get("neighbor_future", False)
        or model.get("sigma_conditioning", False)
        or cfg.get("ema_warmup", False)
        or not cfg.get("data_augmentation", {}).get("enabled")
        or Path(config["output"]).resolve() != source_run
    ):
        raise ValueError("Source must be an actual fixed-sigma, augmented G-score run")
    expected_info = dict(
        global_batch=2048, microbatch_per_rank=256,
        updates_per_epoch=462, train_samples=947912,
    )
    for key, value in expected_info.items():
        if info.get(key) != value:
            raise ValueError(f"Source model_info.{key} must equal {value}")
    world_size = info.get("world_size")
    accum = info.get("gradient_accumulation")
    if (
        world_size not in (4, 8)
        or accum not in (1, 2)
        or world_size * info["microbatch_per_rank"] * accum != 2048
    ):
        raise ValueError(
            f"Source model_info world_size={world_size} / gradient_accumulation={accum} "
            f"must multiply with microbatch_per_rank=256 to global_batch=2048"
        )
    if (
        status.get("state") != "complete" or status.get("epoch") != 529
        or status.get("step") != 244398
        or info["training_budget"]["planned_epochs"] != 529
        or info["training_budget"]["planned_optimizer_updates"] != 244398
    ):
        raise ValueError("Source must have completed all 529 epochs / 244398 updates")


def make_config(original, run, target_sigma=None):
    config = copy.deepcopy(original)
    config["output"] = config["paths"]["run_dir"] = str(run)
    config["training"].update(CHANGES)
    if target_sigma is not None:
        if target_sigma not in ALLOWED_SIGMAS:
            raise ValueError(f"Unsupported target_sigma={target_sigma!r}; expected one of {ALLOWED_SIGMAS}")
        config["training"]["sigma"] = float(target_sigma)
    return config


PREFLIGHT = r'''
import json, sys, torch
from pathlib import Path
from score_function.utils.config import load_config
from score_function.utils.dataset import EpochBatchSampler, ShardedDataset
from score_function.utils.training_budget import training_budget
from score_function.utils.train_utils import file_hash
from score_function.utils.planner_utils import planner_identity
from score_function.model.score_branch import build_model
torch.set_num_threads(2)
c = load_config(sys.argv[1])
if c != json.loads(Path(sys.argv[1]).read_text()):
    raise ValueError("Generated config did not round-trip unchanged")
if file_hash(c['cache']) != sys.argv[2]:
    raise ValueError("Cache index differs from the original S10-G training run")
dataset = ShardedDataset(c['cache'], 'train')
if len(dataset) != 947912:
    raise ValueError(f"Expected 947912 training frames, got {len(dataset)}")
if dataset.metadata['planner'] != planner_identity(c):
    raise ValueError("Frozen DP checkpoint/normalizers/sources differ from the original cache")
budget = training_budget(c['training'], len(dataset))
if (budget['updates_per_epoch'], budget['planned_epochs'], budget['planned_optimizer_updates']) != (231,1058,244398):
    raise ValueError(f"Unexpected update budget: {budget}")
sampler = EpochBatchSampler(len(dataset), 4096, 512, 0, 8)
if sampler.updates != 231:
    raise ValueError("Sampler update accounting differs from the intended budget")
del dataset
torch.manual_seed(c['training']['seed'])
model = build_model(c, 'cpu').train()
out = model(torch.zeros(2,80,4), torch.zeros(2,107,192), torch.zeros(2,192))
if out.shape != (2,80,4) or not torch.isfinite(out).all():
    raise ValueError("Invalid score model output")
out.square().mean().backward()
if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
    raise ValueError("Invalid score model gradients")
print(json.dumps({'budget': budget, 'parameters': sum(p.numel() for p in model.parameters()),
                  'cache_sha256': sys.argv[2], 'world_size':8, 'gradient_accumulation':1}))
'''


def prepare(args):
    source_run, destination = args.source_run.expanduser().resolve(), args.experiment.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Experiment exists; use its runner or choose a new directory: {destination}")
    if source_run == destination or source_run in destination.parents or destination in source_run.parents:
        raise ValueError("New experiment must be outside the original S10-G run")
    score = source_run / "score"
    names = ("config.json", "model_info.json", "status.json", "provenance.json")
    originals = {name: read(score / name) for name in names}
    original, info, status, provenance = (originals[name] for name in names)
    validate_reference(original, info, status, source_run)
    reference_hashes = {name: digest(score / name) for name in names}
    cache = Path(original["cache"])
    if not cache.is_file() or digest(cache) != provenance["cache_sha256"]:
        raise ValueError("Source cache index missing or changed since S10-G training")
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for name in names:
            write(destination / "reference" / name, originals[name])
        frozen = destination / "code"
        candidates = [Path(p).expanduser().resolve() for p in args.source_code]
        candidates += [source_run.parent.parent / "code/fixed", CODE]
        origins = helpers.restore_original_sources(
            frozen, provenance["sources"], candidates, candidates
        )
        budget_path = frozen / "score_function/utils/training_budget.py"
        old_budget = budget_module(budget_path)
        requested_sigma = getattr(args, "target_sigma", None)
        effective_sigma = float(original["training"]["sigma"] if requested_sigma is None else requested_sigma)
        label = sigma_tag(effective_sigma)
        run = destination / f"runs/{label}-b4096"
        config = make_config(original, run, target_sigma=requested_sigma)
        config_changes = dict(CHANGES)
        if effective_sigma != float(original["training"]["sigma"]):
            config_changes["sigma"] = effective_sigma
        new_budget = budget_module(CODE / "score_function/utils/training_budget.py")
        budget = new_budget.training_budget(config["training"], info["train_samples"])
        if (budget["planned_epochs"], budget["planned_optimizer_updates"]) != (1058, 244398):
            raise ValueError(f"Unexpected fixed-update budget: {budget}")
        for step in range(244398):
            before = old_budget.learning_rate_at_step(original["training"], step, 462, 5e-4)
            after = new_budget.learning_rate_at_step(config["training"], step, 231, 5e-4)
            if before != after:
                raise ValueError(f"LR differs from original source at optimizer step {step}")
        shutil.copy2(CODE / "score_function/utils/training_budget.py", budget_path)
        actual = sources(frozen)
        changed = [name for name in actual if actual[name] != provenance["sources"].get(name)]
        if changed != ["utils/training_budget.py"]:
            raise ValueError(f"Unexpected training source changes: {changed}")
        launcher_hashes = {}
        for name in ("train_score_branch.py", "scripts/train.sh"):
            target = frozen / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(CODE / name, target)
            launcher_hashes[name] = digest(target)
        config_path = destination / "config.json"
        write(config_path, config)
        root = Path(original["paths"]["root"])
        env = helpers.clean_env(frozen, root)
        for key in ("planner_dir", "devkit_dir"):
            path = Path(original["paths"][key])
            path = path if path.is_absolute() else root / path
            env["PYTHONPATH"] += ":" + str(path)
        print("Checking actual cache, frozen DP identity and score forward/backward on CPU...", flush=True)
        result = subprocess.run(
            [args.python, "-c", PREFLIGHT, str(config_path), provenance["cache_sha256"]],
            cwd=frozen, env=env, text=True, capture_output=True,
        )
        (destination / "preflight.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"CPU preflight failed; see {destination / 'preflight.log'}")
        preflight = json.loads(result.stdout.strip().splitlines()[-1])
        write(destination / "preflight.json", preflight)
        if {name: digest(score / name) for name in names} != reference_hashes:
            raise ValueError("Source run metadata changed during preparation")
        runner = destination / "run.py"
        shutil.copy2(CODE / "scripts/run_nuplan_batch4096.py", runner)
        plan = dict(
            schema_version=1, name=f"nuplan-{label}-b4096-u244398", world_size=8,
            code=str(frozen), config=str(config_path), run=str(run),
            expected=EXPECTED, code_sha256=actual, launcher_sha256=launcher_hashes,
            config_sha256=digest(config_path), reference_cache_sha256=provenance["cache_sha256"],
            runner_sha256=digest(runner), source_run=str(source_run),
            source_metadata_sha256=reference_hashes, source_origins=origins,
            source_changes=changed, config_changes=config_changes,
            lr_equal_at_every_optimizer_step=True, training_budget=budget,
            from_scratch=True, evaluation_checkpoint="score/final_ema.pt",
        )
        write(destination / "plan.json", plan)
        print(json.dumps({"experiment": str(destination), "expected": EXPECTED,
                          "config": str(config_path), "ready": True}, indent=2))
        return plan
    except Exception as exc:
        write(destination / "prepare_failure.json", {"error": repr(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=Path(
        "/home/data/wyk/outputs/score_aligned_1004/G_sigma_1012_8gpu_v1/runs/S10-G"))
    parser.add_argument("--experiment", type=Path, default=Path(
        "/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202"))
    parser.add_argument("--source-code", type=Path, action="append", default=[],
                        help="Additional directories containing the original score_function sources")
    parser.add_argument("--target-sigma", type=float, choices=ALLOWED_SIGMAS, default=None,
                        help="Optional fixed sigma override (e.g. 0.05 to prepare S05-G-b4096 from S10-G provenance)")
    parser.add_argument("--python", default=sys.executable)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
