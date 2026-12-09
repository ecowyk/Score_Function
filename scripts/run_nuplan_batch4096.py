#!/usr/bin/env python3
"""Run one prepared nuPlan S10-G batch4096 experiment and export its final EMA."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


EXPECTED = {
    "train_samples": 947912,
    "global_batch": 4096,
    "microbatch_per_rank": 512,
    "gradient_accumulation": 1,
    "updates_per_epoch": 231,
    "epochs": 1058,
    "optimizer_updates": 244398,
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_hashes(code):
    package = Path(code) / "score_function"
    return {p.relative_to(package).as_posix(): digest(p) for p in sorted(package.rglob("*.py"))}


def gpu_ids(value):
    parts = value.split(",")
    if len(parts) != 8 or any(not part.isdigit() for part in parts):
        raise ValueError("Provide exactly eight nonnegative physical GPU IDs")
    result = [int(part) for part in parts]
    if len(set(result)) != 8:
        raise ValueError("GPU IDs must be unique")
    return result


def verify_inputs(plan):
    if plan.get("world_size") != 8 or plan.get("expected") != EXPECTED:
        raise ValueError("Prepared plan does not describe the fixed nuPlan batch4096 experiment")
    for key in ("code", "config", "run"):
        if not Path(plan[key]).is_absolute():
            raise ValueError(f"Plan {key} must be an absolute path")
    code = Path(plan["code"])
    if not plan.get("code_sha256") or source_hashes(code) != plan["code_sha256"]:
        raise ValueError("Frozen training sources changed or are missing")
    launchers = plan.get("launcher_sha256", {})
    if set(launchers) != {"train_score_branch.py", "scripts/train.sh"}:
        raise ValueError("Both frozen launcher files must be SHA256-bound")
    for relative, expected in launchers.items():
        if digest(code / relative) != expected:
            raise ValueError(f"Frozen launcher changed: {relative}")
    if digest(plan["config"]) != plan["config_sha256"]:
        raise ValueError("Prepared training config changed")
    config = read(plan["config"])
    run = Path(plan["run"]).resolve()
    root = Path(config["paths"]["root"])
    configured_run = Path(config["paths"]["run_dir"])
    if not configured_run.is_absolute():
        configured_run = root / configured_run
    if Path(config["output"]).resolve() != run or configured_run.resolve() != run:
        raise ValueError("Config output does not match the prepared experiment")
    cache = Path(config["cache"])
    if not cache.is_absolute():
        raise ValueError("Prepared cache index must have an absolute path")
    if digest(cache) != plan["reference_cache_sha256"]:
        raise ValueError("Cache index differs from the reference S10-G training run")
    cfg = config["training"]
    if cfg["batch_size"] != 4096 or cfg["microbatch_size"] != 512:
        raise ValueError("Require global batch4096 and per-rank microbatch512")
    if cfg.get("early_stopping", True):
        raise ValueError("Early stopping must remain disabled")
    updates = EXPECTED["train_samples"] // cfg["batch_size"]
    epochs = max(cfg["max_epochs"], math.ceil(cfg.get("minimum_updates", 0) / updates))
    if updates != 231 or epochs != 1058 or epochs * updates != 244398:
        raise ValueError("Prepared config no longer matches the exact optimizer update budget")
    return config


def clean_env(code, gpus=None):
    env = dict(os.environ)
    for key in list(env):
        if key in {
            "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR",
            "MASTER_PORT", "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE", "RAY_ADDRESS",
        } or key.startswith("TORCHELASTIC_"):
            env.pop(key)
    # Frozen package first and exclusively; configure_runtime adds the explicit
    # DP/devkit paths from the inherited config when training needs them.
    env.update(
        PYTHONPATH=str(Path(code).resolve()),
        CUDA_VISIBLE_DEVICES="" if gpus is None else ",".join(map(str, gpus)),
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        SCORE_FUNCTION_PROGRESS="off",
    )
    return env


EXPORT_WORKER = r'''
import copy, json, sys
from pathlib import Path
import torch
from score_function.utils.config import load_config, model_config
from score_function.utils.train_utils import (
    atomic_write, file_hash, load_tensor, source_hashes, training_signature,
)
from score_function.utils.training_budget import training_budget

payload = json.load(sys.stdin)
plan, plan_sha = payload['plan'], payload['plan_sha256']
expected, score = plan['expected'], Path(plan['run']) / 'score'
torch.set_num_threads(2)
cfg = load_config(plan['config'])
last_hash = file_hash(score / 'last.pt')
checkpoint = load_tensor(score / 'last.pt')
status = json.loads((score / 'status.json').read_text())
info = json.loads((score / 'model_info.json').read_text())
provenance = json.loads((score / 'provenance.json').read_text())
saved_config = json.loads((score / 'config.json').read_text())

def require(condition, message):
    if not condition:
        raise ValueError(message)

def canonical(config):
    result = copy.deepcopy(config)
    result['model'] = model_config(result['model'])
    if str(result.get('runtime', {}).get('device', '')).startswith('cuda'):
        result['runtime']['device'] = 'cuda'
    return result

sources = source_hashes()
require(sources == plan['code_sha256'] == provenance['sources'] == checkpoint['sources'],
        'Final checkpoint training sources do not match the prepared experiment')
require(file_hash(cfg['cache']) == plan['reference_cache_sha256'] == provenance['cache_sha256'],
        'Final checkpoint cache provenance changed')
require(canonical(checkpoint['config']) == canonical(saved_config) == canonical(cfg),
        'Final checkpoint/config.json differs from the prepared config')
signature = training_signature(cfg, provenance['cache_sha256'], plan['world_size'])
require(checkpoint['signature'] == provenance['signature'] == signature,
        'Final checkpoint training signature changed')
require(info['world_size'] == plan['world_size'] == len(checkpoint['ranks']) == 8,
        'Final checkpoint rank count mismatch')
for key in ('train_samples', 'global_batch', 'microbatch_per_rank',
            'gradient_accumulation', 'updates_per_epoch'):
    require(info[key] == expected[key], 'Final model_info mismatch: ' + key)
budget = training_budget(cfg['training'], expected['train_samples'])
require(checkpoint['training_budget'] == info['training_budget'] == status['training_budget'] == budget,
        'Final training budget records disagree')
require(budget['planned_epochs'] == expected['epochs'] and
        budget['planned_optimizer_updates'] == expected['optimizer_updates'],
        'Final optimizer update budget mismatch')
require(checkpoint.get('finished') and checkpoint.get('termination') == 'epoch_budget_exhausted'
        and status.get('state') == 'complete' and status.get('termination') == 'epoch_budget_exhausted',
        'Training did not complete its full epoch/update budget')
require(checkpoint['epoch'] == status['epoch'] == expected['epochs'] and
        checkpoint['step'] == status['step'] == expected['optimizer_updates'] and
        checkpoint.get('cursor') == 0, 'Final epoch/step/cursor mismatch')
presentations = expected['global_batch'] * expected['optimizer_updates']
require(checkpoint.get('sample_presentations') == status.get('sample_presentations') == presentations
        == budget['planned_sample_presentations'], 'Final sample presentation count mismatch')
require(checkpoint.get('sigma_score') == cfg['training']['sigma'] and
        cfg['training']['sigma'] in (0.05, 0.1),
        'Final checkpoint sigma mismatch')
require(checkpoint.get('method') == cfg['method'] and checkpoint.get('schema_version') == 1,
        'Final checkpoint method/schema mismatch')
cache_metadata = json.loads(Path(cfg['cache']).read_text())['metadata']
require(checkpoint['planner'] == cache_metadata['planner'] and
        checkpoint['ego_normalizer'] == cache_metadata['ego_normalizer'],
        'Final checkpoint frozen planner/normalizer differs from the training cache')
ema, raw = checkpoint['ema_branch'], checkpoint['score_branch']
require(ema and set(ema) == set(raw), 'EMA/raw parameter keys disagree')
for key, value in ema.items():
    require(torch.is_tensor(value) and value.shape == raw[key].shape and
            torch.isfinite(value).all().item(), 'Invalid final EMA tensor: ' + key)
require(file_hash(score / 'last.pt') == last_hash, 'last.pt changed during final export')

metadata = {
    'source_last_sha256': last_hash, 'experiment_plan_sha256': plan_sha,
    'signature': signature, 'sources': sources, 'training_budget': budget,
    'model_info': info, 'training_provenance': provenance,
}
final = {key: checkpoint[key] for key in (
    'schema_version', 'method', 'planner', 'ego_normalizer', 'sigma_score',
    'config', 'epoch', 'step',
)}
final.update(
    score_branch=ema, weight_kind='ema', cache_sha256=provenance['cache_sha256'],
    val_dsm=None, criterion='final_epoch_ema_not_validation_selected', export_provenance=metadata,
)
for key in ('sigma_mode', 'sigma_levels'):
    if key in checkpoint or key in cfg['training']:
        final[key] = checkpoint.get(key, cfg['training'].get(key))
target = score / 'final_ema.pt'
if target.exists():
    old = load_tensor(target)
    require(old.get('export_provenance') == metadata and old.get('weight_kind') == 'ema'
            and old.get('epoch') == checkpoint['epoch'] and old.get('step') == checkpoint['step'],
            'Existing final_ema.pt has different provenance; refusing overwrite')
    require(set(old['score_branch']) == set(ema) and all(
        torch.equal(old['score_branch'][key], value) for key, value in ema.items()),
        'Existing final_ema.pt contains different weights; refusing overwrite')
else:
    atomic_write(target, final, tensor=True)
result = {
    'epoch': checkpoint['epoch'], 'step': checkpoint['step'],
    'sample_presentations': presentations, 'final_ema': str(target),
    'final_ema_sha256': file_hash(target), **metadata,
}
atomic_write(score / 'final_ema_export.json', result)
print(json.dumps({key: result[key] for key in (
    'epoch', 'step', 'sample_presentations', 'final_ema', 'final_ema_sha256',
)}, ensure_ascii=False))
'''


def run(args):
    experiment = args.experiment.expanduser().resolve()
    plan_path = experiment / "plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Prepare this experiment first: {plan_path}")
    with (experiment / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This experiment is already running/exporting") from exc
        plan_hash = digest(plan_path)
        plan = read(plan_path)
        if plan.get("runner_sha256") and digest(__file__) != plan["runner_sha256"]:
            raise ValueError("Prepared runner changed; use the original experiment run.py")
        verify_inputs(plan)
        devices = gpu_ids(args.gpus)
        score = Path(plan["run"]) / "score"
        if not args.export_only:
            if args.resume:
                if not (score / "last.pt").is_file():
                    raise FileNotFoundError("--resume requires this experiment's score/last.pt")
            elif score.exists():
                raise FileExistsError("Existing score directory: use --resume or --export-only")
            command = [
                "bash", str(Path(plan["code"]) / "scripts/train.sh"),
                "--python", args.python, "--gpus", ",".join(map(str, devices)),
                "--config", plan["config"], "--progress", "off",
            ]
            if args.resume:
                command.append("--resume")
            print(
                f"Starting {plan.get('name', 'nuPlan G-b4096')}: "
                "8 GPUs x 512 x accumulation1; 244398 updates.",
                flush=True,
            )
            subprocess.run(command, cwd=plan["code"], env=clean_env(plan["code"], devices), check=True)
        if digest(plan_path) != plan_hash:
            raise ValueError("Experiment plan changed while running")
        verify_inputs(plan)
        print("Verifying completed training and exporting final EMA on CPU...", flush=True)
        subprocess.run(
            [args.python, "-c", EXPORT_WORKER],
            input=json.dumps({"plan": plan, "plan_sha256": plan_hash}),
            text=True, cwd=plan["code"], env=clean_env(plan["code"]), check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--export-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
