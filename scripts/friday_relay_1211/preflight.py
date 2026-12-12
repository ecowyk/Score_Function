#!/usr/bin/env python3
"""CPU preflight check before launching the Friday 3-task auto-relay."""
import argparse
import json
import math
import re
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from score_function.utils.config import load_config, model_config
from score_function.utils.training_budget import learning_rate_at_step, training_budget
from scripts.fork_g_continuation import verify_training_cache
from scripts.friday_relay_1211 import relay
from scripts.prepare_nuplan_batch4096 import validate_reference

ROOT = Path("/home/data/wyk").resolve()
EXP = ROOT / "dataset/nuplan/exp"


def check_schedules():
    cfg_cd = dict(
        lr_schedule="cosine_decay",
        learning_rate=5e-4,
        min_learning_rate=1e-5,
        warmup_epochs=0,
        max_epochs=150,
        minimum_updates=0,
    )
    lr0 = learning_rate_at_step(cfg_cd, 0, 231, 5e-4)
    lrmid = learning_rate_at_step(cfg_cd, 150 * 231 // 2, 231, 5e-4)
    lrend = learning_rate_at_step(cfg_cd, 150 * 231 - 1, 231, 5e-4)
    assert math.isclose(lr0, 5e-4, rel_tol=1e-6), lr0
    assert 2.4e-4 < lrmid < 2.7e-4, lrmid
    assert math.isclose(lrend, 1e-5, rel_tol=1e-6), lrend

    print(f"[OK] LR schedules verified (cosine_decay: {lr0:.1e} -> {lrmid:.2e} -> {lrend:.1e})")


def check_models():
    import torch
    from score_function.model.score_branch import ScoreFunctionBranch

    x = torch.randn(2, 80, 4)
    c = torch.randn(2, 107, 192)
    r = torch.randn(2, 192)

    m1 = ScoreFunctionBranch(hidden_dim=192, num_heads=6, context_dim=192, temporal_attention=True, num_blocks=1)
    y1 = m1(x, c, r)
    assert y1.shape == (2, 80, 4) and torch.isfinite(y1).all()
    p1 = sum(p.numel() for p in m1.parameters())

    m4 = ScoreFunctionBranch(hidden_dim=256, num_heads=8, context_dim=192, temporal_attention=True, num_blocks=4)
    y4 = m4(x, c, r)
    y4.square().mean().backward()
    assert y4.shape == (2, 80, 4) and torch.isfinite(y4).all()
    p4 = sum(p.numel() for p in m4.parameters())
    assert model_config({"hidden_dim": 192, "num_blocks": 1}) == model_config({"hidden_dim": 192})
    print(f"[OK] Models verified: 1-block 192d = {p1/1e6:.2f}M params | 4-block 256d = {p4/1e6:.2f}M params")


def check_deep_chain(task):
    """Plan both stages before interrupting the old run, including on the first launch."""
    main = task["main_stage"]
    score = main["src_score"]
    info = relay.read_json(score / "model_info.json")
    source = load_config(score / "config.json", ROOT)
    validate_reference(source, info, relay.read_json(score / "status.json"), score.parent)
    verify_training_cache(source, relay.read_json(score / "provenance.json")["cache_sha256"])
    if source["training"]["sigma"] != 0.1 or task["src_score"] != main["run_root"] / "score":
        raise ValueError("Deep WSD requires the matching S10-G Deep B4096 predecessor")

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "config.json"
        cfg = relay.read_json(score / "config.json")
        for spec, epochs, updates, start_lr, end_lr in (
            (main, 1058, 244398, 5e-5, 5e-4), (task, 150, 34650, 5e-4, 1e-5)
        ):
            planned = relay.stage_config(spec, cfg)
            actual = spec["run_root"] / "train_config.json"
            if actual.exists() and relay.read_json(actual) != planned:
                raise ValueError(f"Conflicting training config: {actual}")
            directory = spec["run_root"] / "score"
            if directory.exists() and not (directory / "last.pt").is_file():
                raise RuntimeError(f"Existing training directory has no resumable last.pt: {directory}")
            relay.atomic_json(path, planned)
            cfg = load_config(path, ROOT)
            cfg["runtime"]["device"] = "cuda:0"  # rank 0 saves the source for the next stage
            tr = cfg["training"]
            budget = training_budget(tr, info["train_samples"])
            if (budget["updates_per_epoch"], budget["planned_epochs"],
                    budget["planned_optimizer_updates"]) != (231, epochs, updates):
                raise ValueError(f"Unexpected {spec['name']} budget: {budget}")
            for step, lr in ((0, start_lr), (updates - 1, end_lr)):
                if not math.isclose(learning_rate_at_step(tr, step, 231, 5e-4), lr):
                    raise ValueError(f"Unexpected {spec['name']} LR at step {step}")
            if spec is main and tr.get("lr_reference_updates_per_epoch") != 462:
                raise ValueError("Deep B4096 warmup must match DP by optimizer update")
            if tr["early_stopping"] or tr["validate_every_epochs"] != spec["validate_every"]:
                raise ValueError("Unexpected stopping or validation schedule")
            relay.check_deep_config(spec, cfg)
            print(f"[OK] {spec['name']}: 8 x 512 x 1, {epochs} epochs, {updates} updates")


def check_server_assets(tasks, num_gpus):
    for spec in relay.prepare_task_specs(num_gpus):
        if spec["name"] not in tasks:
            continue
        if spec["name"] == relay.DEEP_WSD:
            check_deep_chain(spec)
            continue
        with tempfile.TemporaryDirectory() as td:
            config_path = relay.build_train_config(dict(spec, run_root=Path(td)))
            cfg = load_config(str(config_path), str(ROOT))
        if spec["mode"] == "deep":
            source = load_config(str(relay.B2048_SRC / "config.json"), str(ROOT))
            score = relay.B2048_SRC
            info = relay.read_json(score / "model_info.json")
            validate_reference(source, info, relay.read_json(score / "status.json"), score.parent)
            if source["training"]["sigma"] != 0.1:
                raise ValueError("Full deep training needs the original S10-G sigma=0.1 reference")
            verify_training_cache(cfg, relay.read_json(score / "provenance.json")["cache_sha256"])
            tr = cfg["training"]
            if tr != source["training"]:
                raise ValueError("Full deep run must inherit the B2048 training settings")
            budget = training_budget(tr, info["train_samples"])
            if (budget["updates_per_epoch"], budget["planned_epochs"],
                    budget["planned_optimizer_updates"]) != (462, 529, 244398):
                raise ValueError(f"Unexpected full deep training budget: {budget}")
            for step, desired_lr in ((0, 5e-5), (4 * 462, 5e-4), (244398 - 1, 5e-4)):
                if not math.isclose(learning_rate_at_step(tr, step, 462, 5e-4), desired_lr):
                    raise ValueError(f"Full deep run has incorrect learning rate at step {step}")
        print(f"[OK] {spec['name']} source and generated training config verified")

    inputs_cands = [
        EXP / "friday_relay_1211/inputs.json",
        EXP / "b4096_vmin0_rest8_1210/inputs.json",
        EXP / "b4096_launch_gate_1210/inputs.json",
    ]
    found = next((p for p in inputs_cands if p.is_file()), None)
    if found is None:
        raise FileNotFoundError(f"Missing inputs.json in {inputs_cands}")
    data = json.loads(found.read_text(encoding="utf-8"))
    for key in relay.EVAL_CELLS:
        for field in ("k0", "all"):
            if not data.get(key, {}).get(field) or not Path(data[key][field]).is_dir():
                raise FileNotFoundError(f"Missing {field} for {key}")
    print(f"[OK] Evaluation manifest verified: {found} (12 cells)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=relay.DEFAULT_TASKS)
    parser.add_argument("--gpus")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()
    tasks = relay.selected_tasks(args.tasks)
    ids = args.gpus.split(",") if args.gpus is not None else [str(i) for i in range(8)]
    if not all(re.fullmatch(r"0|[1-9][0-9]*", g) for g in ids) or len(set(ids)) != len(ids):
        parser.error("Invalid --gpus list")
    relay.validate_selection(tasks, len(ids))
    check_schedules()
    check_models()
    check_server_assets(tasks, len(ids))
    print("[PREFLIGHT PASS] All Friday relay checks passed.")


if __name__ == "__main__":
    main()
