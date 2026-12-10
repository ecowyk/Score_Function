#!/usr/bin/env python3
"""5-second pure-CPU preflight check before launching the Friday 3-task auto-relay."""
import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from score_function.utils.config import load_config, model_config
from score_function.utils.training_budget import learning_rate_at_step

ROOT = Path("/home/data/wyk").resolve()
EXP = ROOT / "dataset/nuplan/exp"
B4096_SCORE = ROOT / "outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score"
B2048_SCORE = ROOT / "outputs/score_aligned_1004/G_sigma_1012_8gpu_v1/runs/S10-G/score"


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

    cfg_wc = dict(
        lr_schedule="warmup_cosine",
        learning_rate=5e-4,
        warmup_learning_rate=5e-5,
        min_learning_rate=1e-5,
        warmup_epochs=5,
        max_epochs=250,
        minimum_updates=0,
    )
    assert math.isclose(learning_rate_at_step(cfg_wc, 0, 462, 5e-4), 5e-5, rel_tol=1e-6)
    assert math.isclose(learning_rate_at_step(cfg_wc, 5 * 462, 462, 5e-4), 5e-4, rel_tol=1e-6)
    assert math.isclose(learning_rate_at_step(cfg_wc, 250 * 462 - 1, 462, 5e-4), 1e-5, rel_tol=1e-6)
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


def check_server_assets(tasks):
    import copy, tempfile
    deep_source = B2048_SCORE if (B2048_SCORE / "config.json").is_file() else B4096_SCORE
    for label, sdir in (("B4096", B4096_SCORE), ("B2048", B2048_SCORE)):
        wsd = f"{label.lower()}_wsd" in tasks
        deep = "deep4x256" in tasks and sdir == deep_source
        if not (wsd or deep):
            continue
        cfg_p = sdir / "config.json"
        last_p = sdir / "last.pt"
        ok_cfg = cfg_p.is_file()
        ok_last = last_p.is_file()
        if not ok_cfg or (wsd and not ok_last):
            raise FileNotFoundError(f"{label}: config={ok_cfg} last.pt={ok_last} ({sdir})")
        print(f"[OK] {label} required source files found ({sdir})")
        if ok_cfg:
            base_cfg = load_config(str(cfg_p), str(ROOT))
            # Dry-run validate WSD and Deep config schemas
            with tempfile.TemporaryDirectory() as td:
                c_wsd = copy.deepcopy(base_cfg)
                c_wsd["training"].update(
                    max_epochs=150, minimum_epochs=150, minimum_updates=0, warmup_epochs=0,
                    lr_schedule="cosine_decay", learning_rate=5e-4, min_learning_rate=1e-5,
                    early_stopping=False, init_from_checkpoint=str(last_p),
                )
                p1 = Path(td) / "wsd.json"
                p1.write_text(json.dumps(c_wsd), encoding="utf-8")
                load_config(str(p1), str(ROOT))

                c_deep = copy.deepcopy(base_cfg)
                c_deep["model"].update(hidden_dim=256, num_heads=8, num_blocks=4, temporal_attention=True)
                c_deep["training"].update(
                    batch_size=2048, microbatch_size=128, max_epochs=250, minimum_epochs=250,
                    minimum_updates=0, warmup_epochs=5, lr_schedule="warmup_cosine",
                    learning_rate=5e-4, warmup_learning_rate=5e-5, min_learning_rate=1e-5,
                    early_stopping=False,
                )
                p2 = Path(td) / "deep.json"
                p2.write_text(json.dumps(c_deep), encoding="utf-8")
                load_config(str(p2), str(ROOT))
    print("[OK] WSD & Deep4x256 config schemas validated via load_config()")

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
    parser.add_argument("--tasks", default="b4096_wsd,b2048_wsd,deep4x256")
    parser.add_argument("--gpus")
    parser.add_argument("--no-wait", action="store_true")
    tasks = set(parser.parse_args().tasks.split(","))
    if not tasks <= {"b4096_wsd", "b2048_wsd", "deep4x256"}:
        parser.error("Unknown or empty task name")
    check_schedules()
    check_models()
    check_server_assets(tasks)
    print("[PREFLIGHT PASS] All Friday relay checks passed.")


if __name__ == "__main__":
    main()
