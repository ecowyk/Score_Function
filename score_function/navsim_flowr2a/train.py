"""Train the R2m score from cached, frozen FlowR2A scene and status features.

The dataset already normalizes expert trajectories. Only the two modality
embeddings and ScoreFunctionBranch receive gradients. No planner runs here.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

from score_function.navsim_chainflow.train import (
    _lock_output,
    _rank_zero,
    _seed,
    device_batch,
)
from score_function.navsim_dd.runtime import make_normalizer
from score_function.utils import ddp
from score_function.utils.dataset import EpochBatchSampler
from score_function.utils.ema import update_ema
from score_function.utils.progress import Progress, report
from score_function.utils.train_utils import (
    atomic_write,
    capture_rank_rng,
    file_hash,
    fingerprint,
    load_tensor,
    read_json,
    restore_rank_rng,
    sample_noise,
)

from .model import ARCHITECTURE, FlowR2AScore
from .runtime import CHECKPOINT_FORMAT

TRAIN_FORMAT = "navsim-flowr2a-train-v1"
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/navsim_flowr2a_b512_e100_R2m.json"


def check_config(cfg):
    if (
        cfg["model"].get("architecture") != ARCHITECTURE
        or cfg["precision"] != "32-true"
        or cfg["drop_last"] is not True
        or cfg["lr_schedule"] != "linear_warmup_multistep"
        or cfg["condition_augmentation"] != "tokens"
    ):
        raise ValueError("Expected FlowR2A R2m, FP32, full batches and token augmentation")
    for key in (
        "epochs",
        "microbatch_size",
        "global_batch_size",
        "validation_repeats",
        "checkpoint_every_epochs",
        "checkpoint_start_epoch",
    ):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"Invalid positive integer setting {key}")
    for key in ("num_workers", "warmup_epochs", "diagnostic_train_samples"):
        if type(cfg[key]) is not int or cfg[key] < 0:
            raise ValueError(f"Invalid nonnegative integer setting {key}")
    for key in ("sigma", "learning_rate", "warmup_learning_rate", "gradient_clip"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid positive value for {key}")
    for key in ("gamma", "weight_decay", "scene_noise", "ego_noise"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"Invalid nonnegative value for {key}")
    if not (0 < cfg["ema_decay"] < 1 and 0 <= cfg["scene_token_dropout"] <= 1):
        raise ValueError("Invalid EMA or token dropout")
    milestones = cfg["lr_milestones"]
    if (
        cfg["warmup_epochs"] >= cfg["epochs"]
        or cfg["learning_rate"] < cfg["warmup_learning_rate"]
        or not 0 < cfg["lr_gamma"] <= 1
        or cfg["min_learning_rate"] != 0
        or sorted(set(milestones)) != milestones
        or any(type(m) is not int or not cfg["warmup_epochs"] <= m < cfg["epochs"] for m in milestones)
    ):
        raise ValueError("Invalid warmup or LR decay schedule")


def learning_rate(cfg, step, updates_per_epoch):
    """Zero-based optimizer step. Decay after exactly 70 full epochs for R2m."""
    warmup = cfg["warmup_epochs"] * updates_per_epoch
    if step < warmup:
        phase = step / max(1, warmup - 1)
        start = cfg["warmup_learning_rate"]
        return start + phase * (cfg["learning_rate"] - start)
    decays = sum(step >= m * updates_per_epoch for m in cfg["lr_milestones"])
    return cfg["learning_rate"] * cfg["lr_gamma"] ** decays


def augment_conditions(scene, ego, cfg):
    # Mask a whole vector independently per scene token, then perturb both
    # modalities. There is no inverse-dropout scaling or change to the cache.
    mask = torch.rand((*scene.shape[:2], 1), device=scene.device) < cfg["scene_token_dropout"]
    scene = scene.masked_fill(mask, 0.0) + cfg["scene_noise"] * torch.randn_like(scene)
    return scene, ego + cfg["ego_noise"] * torch.randn_like(ego)


def load_training_data(cache_dir):
    from .cache import FlowDataset

    training, validation = (FlowDataset(cache_dir, split) for split in ("train", "val"))
    if training.manifest["cache_fingerprint"] != validation.manifest["cache_fingerprint"]:
        raise ValueError("Training and validation must share one frozen feature cache")
    return training, validation


def _loader(dataset, cfg, sampler=None, indices=None):
    workers = cfg["num_workers"]
    options = {"pin_memory": torch.cuda.is_available(), "generator": torch.Generator().manual_seed(1947)}
    if sampler is None:
        if indices is None:
            indices = range(len(dataset))
        else:
            workers = 0  # 1,024 train diagnostics, partitioned across the ranks.
        dataset = Subset(dataset, indices[ddp.rank() :: ddp.world_size()])
        options["batch_size"] = cfg["microbatch_size"]
    else:
        options["batch_sampler"] = sampler
    if workers:
        options.update(persistent_workers=True, multiprocessing_context="spawn", prefetch_factor=1)
    return DataLoader(dataset, num_workers=workers, **options)


def _accumulate(totals, error):
    totals[0] += error[..., :2].detach().double().sum()
    totals[1] += error[..., 2:].detach().double().sum()
    totals[2] += error[..., :2].numel()


def _metrics(totals, prefix, suffix=""):
    if not torch.isfinite(totals).all() or totals[2] <= 0:
        raise FloatingPointError(f"Empty or nonfinite {prefix} DSM")
    xy, angle = (totals[:2] / totals[2]).tolist()
    return {
        f"{prefix}_dsm{suffix}": (xy + angle) / 2,
        f"{prefix}_xy{suffix}": xy,
        f"{prefix}_heading{suffix}": angle,
    }


def run_training_epoch(loader, wrapped, optimizer, ema, cfg, device, epoch, accumulation):
    wrapped.train()
    model = wrapped.module if isinstance(wrapped, DistributedDataParallel) else wrapped
    updates = len(loader) // accumulation
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    iterator = iter(loader)
    with Progress(f"Train epoch {epoch + 1}", total=updates) as progress:
        for update in range(updates):
            step = epoch * updates + update
            lr = learning_rate(cfg, step, updates)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            for micro in range(accumulation):
                batch = device_batch(next(iterator), device)
                noise = torch.randn_like(batch["target"])
                scene, ego = augment_conditions(batch["scene"], batch["ego"], cfg)
                defer = wrapped is not model and micro + 1 < accumulation
                with wrapped.no_sync() if defer else nullcontext():
                    output = wrapped(batch["target"] + cfg["sigma"] * noise, scene, ego)
                    error = (cfg["sigma"] * output + noise).square()
                    (error.mean() / accumulation).backward()
                _accumulate(totals, error)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            update_ema(ema, model, cfg["ema_decay"])
            progress(update + 1)
    return {"step": step + 1, "lr": lr, **_metrics(ddp.sum_tensor(totals), "train")}


@torch.no_grad()
def validate(models, loader, cfg, device, prefix="val"):
    """No condition augmentation; same per-token perturbations as the R2m trainer."""
    for model in models.values():
        model.eval()
    totals = torch.zeros(len(models), 3, dtype=torch.float64, device=device)
    for raw in loader:
        batch = device_batch(raw, device)
        conditions = [model.prepare_condition(batch["scene"], batch["ego"]) for model in models.values()]
        for repeat in range(cfg["validation_repeats"]):
            noise = sample_noise((8, 4), batch["token"], cfg["validation_seed"], f"validation_{repeat}").to(
                device
            )
            noisy = batch["target"] + cfg["sigma"] * noise
            for index, model in enumerate(models.values()):
                output = model.score(noisy, *conditions[index])
                _accumulate(totals[index], (cfg["sigma"] * output + noise).square())
    ddp.sum_tensor(totals)
    result = {}
    for index, kind in enumerate(models):
        result.update(_metrics(totals[index], prefix, f"_{kind}"))
    return result


def source_identity():
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve().with_name(p + ".py") for p in ("train", "model", "runtime", "cache")]
    paths += sorted((root / "model").rglob("*.py"))
    paths += [
        root / p
        for p in (
            "navsim_chainflow/train.py",
            "navsim_dd/runtime.py",
            "utils/normalizer.py",
            "utils/dataset.py",
            "utils/train_utils.py",
            "utils/ema.py",
            "utils/ddp.py",
        )
    ]
    return {p.relative_to(root).as_posix(): file_hash(p) for p in paths}


def train(cache_dir, output, cfg, device, *, resume=False):
    check_config(cfg)
    device, output = torch.device(device), Path(output)
    rank, world = ddp.rank(), ddp.world_size()
    batch, micro = cfg["global_batch_size"], cfg["microbatch_size"]
    if batch % (micro * world):
        raise ValueError("Global batch must divide evenly between ranks and microbatches")
    accumulation = batch // (micro * world)
    training, validation = load_training_data(cache_dir)
    meta = training.manifest
    make_normalizer(meta["normalizer"])
    if not meta["conditioner_identity"] or not meta["cache_fingerprint"]:
        raise ValueError("Missing frozen cache identity")
    updates = len(training) // batch
    if updates < 1 or len(validation) < 1:
        raise ValueError("Need at least one global batch and nonempty validation")
    generator = torch.Generator().manual_seed(cfg["validation_seed"])
    diag = torch.randperm(len(training), generator=generator)[: cfg["diagnostic_train_samples"]].tolist()
    protocol = {
        "config": {k: v for k, v in cfg.items() if k != "num_workers"},
        "world_size": world,
        "device_type": device.type,
        "cache_fingerprint": meta["cache_fingerprint"],
        "normalizer": meta["normalizer"],
        "conditioner_identity": meta["conditioner_identity"],
        "gradient_accumulation": accumulation,
        "source_identity": source_identity(),
    }
    signature = fingerprint(protocol)
    if len(set(ddp.gather_objects(signature))) != 1:
        raise ValueError("Training configuration differs across ranks")
    last_path = output / "last.pt"

    def setup_output():
        if resume:
            if read_json(output / "run.json")["signature"] != signature:
                raise ValueError("Resume rejected: code, cache, device, world size or configuration changed")
            if not last_path.is_file() and (output / "history.json").exists():
                raise ValueError("Training history exists but its checkpoint is missing")
            return
        if any(p.name != ".train.lock" for p in output.iterdir()):
            raise ValueError("Training output is not empty, use --resume or a new directory")
        atomic_write(
            output / "run.json",
            {
                "signature": signature,
                "protocol": protocol,
                "config": cfg,
                "global_batch": batch,
                "microbatch_per_rank": micro,
                "gradient_accumulation": accumulation,
                "updates_per_epoch": updates,
                "train_samples": len(training),
                "val_samples": len(validation),
                "train_presentations_per_epoch": updates * batch,
                "dropped_samples_per_epoch": len(training) % batch,
                "planned_optimizer_updates": updates * cfg["epochs"],
                "drop_last": True,
                "sigma_in_physical_channels": [cfg["sigma"] * s for s in meta["normalizer"]["std"]],
                "diagnostic_train_indices": diag,
            },
        )

    with ExitStack() as stack:
        _rank_zero(lambda: stack.enter_context(_lock_output(output)))
        _rank_zero(setup_output)
        _seed(cfg["seed"])
        model = FlowR2AScore(cfg["model"]).to(device)
        wrapped = (
            DistributedDataParallel(
                model, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False
            )
            if world > 1
            else model
        )
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        models = {"raw": model, "ema": ema}
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
        history = []
        _seed(cfg["seed"] + rank + 1)
        if resume and last_path.is_file():
            saved = load_tensor(last_path)
            if saved["format"] != TRAIN_FORMAT or saved["signature"] != signature:
                raise ValueError("Resume checkpoint belongs to another training run")
            history = saved["history"]
            if (
                not 1 <= len(history) <= cfg["epochs"]
                or saved["step"] != updates * len(history)
                or any(r["epoch"] != i or r["step"] != i * updates for i, r in enumerate(history, 1))
            ):
                raise ValueError("Invalid training history")
            for kind, module in models.items():
                module.load_state_dict(saved[kind], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            restore_rank_rng(saved["rng_by_rank"][rank], device)

        def publish():
            # last.pt is authoritative, so interrupted exports can be repaired on resume.
            atomic_write(output / "history.json", history)
            epoch = history[-1]["epoch"]
            final = epoch == cfg["epochs"]
            for kind, module in models.items():
                data = {
                    "format": CHECKPOINT_FORMAT,
                    "model": cfg["model"],
                    "normalizer": meta["normalizer"],
                    "conditioner_identity": meta["conditioner_identity"],
                    "sigma": cfg["sigma"],
                    "gamma": cfg["gamma"],
                    "config": cfg,
                    "cache_fingerprint": meta["cache_fingerprint"],
                    "training_signature": signature,
                    "state_dict": module.state_dict(),
                    "epoch": epoch,
                    "weight_kind": kind,
                    "val_dsm": history[-1][f"val_dsm_{kind}"],
                }
                if epoch >= cfg["checkpoint_start_epoch"] and epoch % cfg["checkpoint_every_epochs"] == 0:
                    atomic_write(output / f"epoch_{epoch:04d}_{kind}.pt", data, tensor=True)
                if final:
                    atomic_write(output / f"final_{kind}.pt", data, tensor=True)
            if final:
                atomic_write(
                    output / "TRAINING_COMPLETE.json",
                    {
                        "signature": signature,
                        "epochs": epoch,
                        "step": history[-1]["step"],
                        "final_raw_sha256": file_hash(output / "final_raw.pt"),
                        "final_ema_sha256": file_hash(output / "final_ema.pt"),
                    },
                )

        if history:
            _rank_zero(publish)
        report(
            f"FlowR2A R2m | {len(training)} train, {len(validation)} val | "
            f"{world} ranks × {micro} × {accumulation} = {batch}, {updates} updates/epoch"
        )
        sampler = EpochBatchSampler(len(training), batch, micro, rank, world, cfg["seed"])
        train_loader = _loader(training, cfg, sampler=sampler)
        val_loader = _loader(validation, cfg)
        diag_loader = _loader(training, cfg, indices=diag) if diag else None
        for epoch in range(len(history), cfg["epochs"]):
            started = time.perf_counter()
            sampler.epoch = epoch
            row = run_training_epoch(train_loader, wrapped, optimizer, ema, cfg, device, epoch, accumulation)
            row["epoch"] = epoch + 1
            row.update(validate(models, val_loader, cfg, device))
            if diag_loader is not None:
                row.update(validate(models, diag_loader, cfg, device, "diagnostic_train"))
            history.append(row)
            rng = ddp.gather_objects(capture_rank_rng(device))

            def save(row=row, rng=rng):
                atomic_write(
                    last_path,
                    {
                        "format": TRAIN_FORMAT,
                        "signature": signature,
                        "history": history,
                        "step": row["step"],
                        "raw": model.state_dict(),
                        "ema": ema.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "rng_by_rank": rng,
                    },
                    tensor=True,
                )
                publish()

            _rank_zero(save)
            report(
                f"epoch {epoch + 1}/{cfg['epochs']} | step {row['step']} | "
                f"train DSM {row['train_dsm']:.6f} val RAW {row['val_dsm_raw']:.6f} "
                f"EMA {row['val_dsm_ema']:.6f} | lr={row['lr']:.8g} | {time.perf_counter() - started:.1f}s"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = read_json(args.config)
    if args.workers is not None:
        cfg["num_workers"] = args.workers
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "1")))
    ddp.setup(device)
    try:
        train(args.cache_dir, args.output, cfg, device, resume=args.resume)
    finally:
        ddp.close()


if __name__ == "__main__":
    main()
