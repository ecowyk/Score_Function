"""Fixed-sigma DSM learning and fixed-noise validation for one epoch."""

from contextlib import nullcontext

import torch

from score_function.loss import fixed_sigma_dsm_loss
from score_function.utils import ddp
from score_function.utils.dataset import build_data_loader, device_batch
from score_function.utils.ema import update_ema
from score_function.utils.neighbor import neighbor_kwargs
from score_function.utils.progress import Progress
from score_function.utils.train_utils import sample_noise
from score_function.utils.training_budget import learning_rate_at_step


def dsm_target(target, model):
    """Keep DP inputs and augmentation on 80 samples. Crop only the DSM target."""
    length = getattr(model, "future_len", 80)
    if length == 40:
        if target.ndim != 3 or target.shape[1:] != (80, 4):
            raise ValueError("4 s training requires a normalized DP ego target [B,80,4]")
        return target[:, :40, :].contiguous()
    return target


@torch.no_grad()
def validate_epoch(models, dataset, cfg, device, *, description="Validation"):
    """No padding/duplicate validation frames; all ranks reduce sums and counts."""
    if len({getattr(m, "future_len", 80) for m in models.values()}) != 1:
        raise ValueError("Raw and EMA validation require the same DSM horizon")
    reference = next(iter(models.values()))
    for model in models.values():
        model.eval()
    totals = torch.zeros(len(models) + 1, dtype=torch.float64, device=device)
    batches = build_data_loader(
        dataset, cfg, indices=list(range(ddp.rank(), len(dataset), ddp.world_size()))
    )
    total = len(batches) * cfg["validation_repeats"] * len(models)
    with Progress(description, total=total, unit="forward") as display:
        completed = 0
        for cpu_batch in batches:
            batch = device_batch(cpu_batch, device)
            target = dsm_target(batch["target"], reference)
            for repeat in range(cfg["validation_repeats"]):
                noise = sample_noise(
                    tuple(target.shape[1:]), batch["tokens"], cfg["validation_seed"], f"clean_validation_{repeat}"
                ).to(device)
                noisy = target + cfg["sigma"] * noise
                for index, model in enumerate(models.values()):
                    score = model(noisy, batch["context"], batch["route"], **neighbor_kwargs(batch))
                    error = (cfg["sigma"] * score + noise).square()
                    totals[index] += error.double().sum()
                    completed += 1
                    display(completed)
                totals[-1] += noise.numel()
    ddp.sum_tensor(totals)
    if not torch.isfinite(totals).all() or totals[-1] <= 0:
        raise FloatingPointError("Invalid/empty validation")
    return {name: (totals[i] / totals[-1]).item() for i, name in enumerate(models)}


def train_epoch(
    data_loader,
    model,
    optimizer,
    cfg,
    ema,
    device,
    *,
    start_step,
    start_update,
    updates_per_epoch,
    accumulation,
    next_lr,
    distributed_model=None,
    batch_transform=None,
):
    """Yield each completed optimizer update so the driver can save exact progress.

    The scientific loop is explicit: perturb the expert trajectory, predict its
    score, minimize DSM, clip gradients, update AdamW, and update EMA.
    """
    wrapped = distributed_model if distributed_model is not None else model
    averaged = ema
    world = ddp.world_size()
    batches = iter(data_loader)
    model.train()
    step = start_step
    for update in range(start_update, updates_per_epoch):
        lr = learning_rate_at_step(cfg, step, updates_per_epoch, next_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        update_loss = 0.0
        sample_presentations = 0
        for micro in range(accumulation):
            batch = device_batch(next(batches), device)
            if batch_transform is not None:
                with torch.no_grad():
                    batch = batch_transform(batch)
            target = dsm_target(batch["target"], model)
            sample_presentations += target.shape[0] * world
            noise = torch.randn_like(target)
            sync = wrapped.no_sync() if world > 1 and micro < accumulation - 1 else nullcontext()
            with sync:
                score = wrapped(
                    target + cfg["sigma"] * noise,
                    batch["context"],
                    batch["route"],
                    **neighbor_kwargs(batch),
                )
                loss = fixed_sigma_dsm_loss(score, noise, cfg["sigma"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training DSM")
                (loss / accumulation).backward()
            update_loss += loss.item() / accumulation
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        step += 1
        decay = (
            min(cfg["ema_decay"], (1 + step) / (10 + step))
            if cfg["ema_warmup"]
            else cfg["ema_decay"]
        )
        update_ema(averaged, model, decay)
        yield {
            "step": step,
            "cursor": update + 1,
            "train_dsm": update_loss,
            "lr": lr,
            "sample_presentations": sample_presentations,
        }
