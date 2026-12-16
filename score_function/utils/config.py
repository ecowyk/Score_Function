"""One independent, explicit protocol for clean-space score learning."""

import copy
import json
import math
import os
import sys
from pathlib import Path

from score_function.utils.progress_projection import validate_min_progress_ratio
from score_function.utils.speed_gate import validate_speed_gate, validate_speed_gate_mode
from score_function.utils.temporal_weights import validate_temporal_ramp
from score_function.utils.train_utils import read_json, resolve_path

METHOD = "score_function_v1"


def model_config(settings):
    """Canonical model settings; checkpoints predating this option predict scores."""
    result = dict(settings)
    result.setdefault("parameterization", "score")
    if result["parameterization"] not in ("score", "energy"):
        raise ValueError("model.parameterization must be 'score' or 'energy'")
    if "num_blocks" in result:
        nb = result["num_blocks"]
        if not isinstance(nb, int) or isinstance(nb, bool) or nb < 1:
            raise ValueError("model.num_blocks must be a positive integer")
        if nb == 1:
            result.pop("num_blocks")
    return result


def load_config(path, root=None, overrides=()):
    config = copy.deepcopy(read_json(path))
    # Materialize the default before applying CLI overrides to legacy configs.
    config["model"] = model_config(config["model"])
    config["model"].setdefault("num_blocks", 1)
    config["refinement"].setdefault("speed_gate_mode", "all")
    for expression in overrides:
        key, value = expression.split("=", 1)
        parts, node = key.split("."), config
        for part in parts[:-1]:
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"Unknown configuration key: {key}")
        node[parts[-1]] = json.loads(value)
    config["model"] = model_config(config["model"])
    if config.get("schema_version") != 1 or config.get("method") != METHOD:
        raise ValueError("Require this project's configs/score_function.json")
    config["paths"]["root"] = str(Path(root or config["paths"]["root"]).expanduser().resolve())
    model, cfg = config["model"], config["training"]
    if (
        model["architecture"] != "temporal_score_function"
        or type(model["future_len"]) is not int
        or model["future_len"] not in (40, 80)
        or model["input_dim"] != 4
        or model["context_dim"] != 192
    ):
        raise ValueError("Require 40 or 80 ego poses, 4 coordinates and 192-wide context")
    if model["future_len"] == 40 and (
        model["parameterization"] != "score" or not model.get("temporal_attention")
        or model.get("neighbor_future", False)
    ):
        raise ValueError("The 40-step DSM requires an ego-only G score without neighbor futures")
    if (
        model["hidden_dim"] <= 0
        or model["num_heads"] <= 0
        or model["hidden_dim"] % model["num_heads"]
        or not 0 <= model["dropout"] < 1
    ):
        raise ValueError("Invalid hidden width/heads/dropout")
    for key in ("pre_dilations", "post_dilations"):
        if not model[key] or any(not isinstance(x, int) or x < 1 for x in model[key]):
            raise ValueError(f"Invalid model.{key}")
    for key in ("temporal_attention", "neighbor_future"):
        if not isinstance(model.get(key, False), bool):
            raise ValueError(f"model.{key} must be boolean")
    if model.get("neighbor_future") and (
        not config["paths"].get("neighbor_cache")
        or config["data"].get("neighbor_batch_size", 0) < 1
    ):
        raise ValueError(
            "Neighbor branch requires paths.neighbor_cache and data.neighbor_batch_size"
        )
    for key in (
        "sigma",
        "max_epochs",
        "batch_size",
        "microbatch_size",
        "learning_rate",
        "warmup_learning_rate",
        "validation_repeats",
        "validate_every_epochs",
        "checkpoint_every_updates",
        "log_every_updates",
        "gradient_clip",
    ):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid training.{key}")
    if (
        not 0 <= cfg["warmup_epochs"] < cfg["max_epochs"]
        or not 1 <= cfg["minimum_epochs"] <= cfg["max_epochs"]
    ):
        raise ValueError("Invalid warmup/minimum/max epochs")
    for key in ("max_epochs", "minimum_epochs", "warmup_epochs", "batch_size", "microbatch_size"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool):
            raise ValueError(f"training.{key} must be an integer")
    minimum_updates = cfg.get("minimum_updates", 0)
    if (
        not isinstance(minimum_updates, int)
        or isinstance(minimum_updates, bool)
        or minimum_updates < 0
    ):
        raise ValueError("training.minimum_updates must be a nonnegative integer")
    if cfg.get("lr_schedule", "validation_plateau") not in (
        "validation_plateau",
        "constant_after_warmup",
        "cosine_decay",
        "warmup_cosine",
    ):
        raise ValueError("Invalid training.lr_schedule")
    if "min_learning_rate" in cfg:
        mlr = cfg["min_learning_rate"]
        if (
            not isinstance(mlr, (int, float))
            or isinstance(mlr, bool)
            or not math.isfinite(mlr)
            or mlr < 0
            or mlr > cfg["learning_rate"]
        ):
            raise ValueError("Invalid training.min_learning_rate")
    if "init_from_checkpoint" in cfg and cfg["init_from_checkpoint"] is not None:
        if not isinstance(cfg["init_from_checkpoint"], str) or not cfg["init_from_checkpoint"].strip():
            raise ValueError("training.init_from_checkpoint must be a non-empty path string or null")
    if not isinstance(cfg.get("early_stopping", True), bool):
        raise ValueError("training.early_stopping must be boolean")
    augmentation = cfg.get("data_augmentation", {"enabled": False})
    if not isinstance(augmentation, dict) or not isinstance(augmentation.get("enabled"), bool):
        raise ValueError("training.data_augmentation.enabled must be boolean")
    if augmentation["enabled"]:
        probability = augmentation.get("probability")
        encoding_batch_size = augmentation.get("encoding_batch_size")
        if (
            not isinstance(probability, (int, float))
            or isinstance(probability, bool)
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
            or not isinstance(encoding_batch_size, int)
            or isinstance(encoding_batch_size, bool)
            or encoding_batch_size < 1
        ):
            raise ValueError("Invalid online augmentation probability/encoding batch size")
    if (
        cfg["batch_size"] % cfg["microbatch_size"]
        or cfg["num_workers"] < 0
        or cfg["weight_decay"] < 0
    ):
        raise ValueError("Invalid batch/workers/weight decay")
    if not 0 <= cfg["ema_decay"] < 1 or not 0 < config["runtime"]["memory_fraction"] <= 1:
        raise ValueError("Invalid EMA/memory fraction")
    if (
        cfg["sampling"] != "uniform_frame_without_replacement"
        or config["checkpoint_selection"] != "minimum validation DSM among initial and EMA branches"
    ):
        raise ValueError("Unsupported sampling/checkpoint selection policy")
    for key in ("shard_size", "preprocess_workers", "encoding_batch_size"):
        if config["data"][key] < 1:
            raise ValueError(f"Invalid data.{key}")
    data = config["data"]
    if (
        not isinstance(data.get("total_scenarios"), int)
        or isinstance(data["total_scenarios"], bool)
        or data["total_scenarios"] < 1
    ):
        raise ValueError("data.total_scenarios must be a positive integer global cap")
    if (
        data["max_scenarios_per_db"] is not None
        or data["timestamp_spacing_s"] is not None
        or not data["expand_scenarios"]
    ):
        raise ValueError(
            "Global protocol requires expansion, no per-DB cap and no timestamp thinning"
        )
    if not isinstance(data.get("selection_seed"), int):
        raise ValueError("data.selection_seed must be an integer")
    ref = config["refinement"]
    if (
        not math.isfinite(ref["gamma"])
        or ref["gamma"] < 0
        or not isinstance(ref["steps"], int)
        or ref["steps"] < 0
    ):
        raise ValueError("Invalid refinement gamma/steps")
    if not isinstance(ref["heading_projection"], bool):
        raise ValueError("heading_projection must be boolean")
    validate_temporal_ramp(
        ref.get("near_horizon_ramp_steps", 0),
        ref.get("near_horizon_ramp_mode", "linear"),
        future_len=model["future_len"],
    )
    validate_min_progress_ratio(ref.get("min_progress_ratio", 0.0))
    validate_speed_gate(
        ref.get("min_speed_mps", 0.0),
        ref.get("speed_horizon_steps", 10),
        future_len=model["future_len"],
    )
    validate_speed_gate_mode(
        ref.get("speed_gate_mode", "all"),
        speed_horizon_steps=ref.get("speed_horizon_steps", 10),
        future_len=model["future_len"],
    )
    if (
        config["smoke"]["frames"] < 1
        or config["smoke"]["updates"] < 1
        or config["smoke"]["learning_rate"] <= 0
    ):
        raise ValueError("Invalid fixed-corruption smoke settings")
    config["output"], config["cache"] = (str(resolve_path(config, k)) for k in ("run_dir", "cache"))
    return config


def configure_runtime(config, require_cuda=True):
    import torch

    device = torch.device(config["runtime"]["device"])
    if device.type == "cuda" and "LOCAL_RANK" in os.environ:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        config["runtime"]["device"] = str(device)
    if require_cuda:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Production cache/train requires CUDA")
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(config["runtime"]["memory_fraction"], device)
    torch.set_num_threads(config["runtime"]["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for key in ("planner_dir", "devkit_dir"):
        path = str(resolve_path(config, key))
        if path not in sys.path:
            sys.path.insert(0, path)
    return device
