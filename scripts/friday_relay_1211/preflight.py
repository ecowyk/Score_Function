#!/usr/bin/env python3
"""5-second pure-CPU preflight check before launching the Friday 3-task auto-relay."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from score_function.utils.config import load_config, model_config
from score_function.utils.training_budget import learning_rate_at_step, training_budget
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


def check_server_assets(tasks, num_gpus):
    for spec in relay.prepare_task_specs(num_gpus):
        if spec["name"] not in tasks:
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
            if relay.file_hash(cfg["cache"]) != relay.read_json(score / "provenance.json")["cache_sha256"]:
                raise ValueError("Full deep training cache differs from the original S10-G cache")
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
    for key in (
        "dp_val_R", "dp_val_NR", "dp_random_R", "dp_random_NR", "dp_hard_R", "dp_hard_NR",
        "flow_val_R", "flow_val_NR", "flow_random_R", "flow_random_NR", "flow_hard_R", "flow_hard_NR",
    ):
        assert key in data and Path(data[key]["k0"]).is_dir(), f"Missing K0 for {key}"
    print(f"[OK] Evaluation manifest verified: {found} (12 cells)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=relay.DEFAULT_TASKS)
    parser.add_argument("--gpus")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()
    tasks = relay.selected_tasks(args.tasks)
    if not tasks <= set(relay.DEFAULT_TASKS.split(",")):
        parser.error("Unknown or empty task name")
    ids = args.gpus.split(",") if args.gpus else [str(i) for i in range(8)]
    if not all(g.isdigit() for g in ids) or len(set(ids)) != len(ids):
        parser.error("Invalid --gpus list")
    if "deep4x256_full" in tasks and len(ids) != 8:
        parser.error("Full B2048 deep training requires exactly 8 GPUs")
    check_schedules()
    check_models()
    check_server_assets(tasks, len(ids))
    print("[PREFLIGHT PASS] All Friday relay checks passed.")


if __name__ == "__main__":
    main()
