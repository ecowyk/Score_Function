"""Matched Diffusion Planner K0 and ungated K20 jobs, with offline audit checks."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


NAMES = ("dp_native_k0", "dp_score_ungated_k20")
SEED = 20260922
METHOD = dict(gamma=0.1, heading_projection=True, min_progress_ratio=0.0,
              near_horizon_ramp_steps=0, near_horizon_ramp_mode="linear",
              min_speed_mps=0.0, speed_horizon_steps=10, speed_gate_mode="all")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(root: Path, score_dir: Path):
    from score_function.utils.planner_utils import load_frozen_planner
    from score_function.utils.train_utils import file_hash, fingerprint
    from urban_driver_score.runtime import load_score

    config = (Path(score_dir) / "config.json").resolve(strict=True)
    weights = (Path(score_dir) / "final_ema.pt").resolve(strict=True)
    # Follow the source paths recorded at training, as in the Plan-R1 run.
    cfg, state, branch, _ = load_score(str(config), str(weights), "cpu")
    tr = cfg["training"]
    require(state["config"] == json.loads(config.read_text())
            and state["criterion"] == "final_epoch_ema_export"
            and (state["epoch"], state["step"], state["sigma_score"]) == (150, 34650, 0.1)
            and cfg["model"].get("num_blocks", 1) == 1
            and tr["batch_size"] == 4096 and tr["lr_schedule"] == "cosine_decay"
            and str(tr.get("init_from_checkpoint", "")).endswith("/S10-G-b4096/score/last.pt")
            and branch.future_len == 80 and tuple(branch.temporal_pos.shape) == (1, 80, 192),
            "DP requires the 8 s S10-G-B4096-WSD E150 final EMA")
    load_frozen_planner(cfg, "cpu")  # Check the full native decoder as well as the encoders.
    return dict(root=cfg["paths"]["root"], config=str(config), weights=str(weights),
                score_sha=[file_hash(config), file_hash(weights)], dp_sha=fingerprint(state["planner"]))


def planner(out: Path, k: int, assets):
    require(k in (0, 20), "Only DP K0/K20 are configured")
    return dict(_target_="dp_planner.MatchedDP", _convert_="all", assets=assets,
                steps=k, audit_dir=str(Path(out) / "audit"), reference_seed=SEED, **METHOD)


def check_trace(trace, k):
    if k == 0:
        require(trace == {"disabled": True, "completed_steps": 0}, "DP K0 must be pass-through")
        return
    expected = dict(METHOD, sigma=0.1, requested_steps=20, completed_steps=20,
                    disabled=False, speed_gated=False, speed_gated_mask=[False],
                    completed_steps_per_sample=[20], progress_projection_applied_steps=0)
    require(k == 20 and trace and all(trace.get(key) == value for key, value in expected.items()),
            "DP K20 must execute 20 ungated steps on every frame")


def _read(out, tokens, k):
    folder = Path(out) / "audit"
    require(k in (0, 20) and tokens and len(tokens) == len(set(tokens))
            and {f.stem for f in folder.glob("*.json")} == set(tokens),
            f"{folder}: incomplete or unexpected DP audits")
    first, frames = {}, 0
    for token in tokens:
        row = json.loads((folder / f"{token}.json").read_text())
        n, time = row["frames"], row["timestamp_us"]
        require(row["token"] == token and row["k"] == k and row["seed"] == SEED
                and row["method"] == METHOD and row["skipped"] == 0
                and type(n) is int and n > 0 and row["updates"] == n*k and type(time) is int,
                f"Invalid DP K{k} frame protocol for {token}")
        # Recompute the official planner_seed without importing torch in the result reader.
        digest = hashlib.sha256(f"{SEED}:{time}".encode()).digest()
        require(row["first_seed"] == int.from_bytes(digest[:8], "big") % (2**63 - 1),
                f"Wrong DP first-frame seed for {token}")
        ego = row["native"]
        require(len(ego) == 80 and all(len(p) == 4 and all(map(math.isfinite, p)) for p in ego),
                f"Invalid DP native 80-pose proposal for {token}")
        first[token] = time, ego
        frames += n
    return first, dict(frames=frames, skipped=0, active=frames if k else 0)


def audit(out, tokens, k):
    return _read(out, tokens, k)[1]


def compare(out0, out20, tokens):
    """Only the first input is shared. Later frames depend on the previous action."""
    zero = _read(out0, tokens, 0)[0]
    twenty = _read(out20, tokens, 20)[0]
    max_xy = max_yaw = 0.0
    bad, exact = [], 0
    for token in tokens:
        t0, a = zero[token]
        t20, b = twenty[token]
        require(t0 == t20, f"Unpaired DP start timestamps for {token}")
        exact += int(a == b)
        xy = max(math.hypot(p[0]-q[0], p[1]-q[1]) for p, q in zip(a, b))
        yaw = max(abs(math.remainder(math.atan2(p[3], p[2])-math.atan2(q[3], q[2]), 2*math.pi))
                  for p, q in zip(a, b))
        max_xy, max_yaw = max(max_xy, xy), max(max_yaw, yaw)
        if xy > 1e-5 or yaw > 1e-5:
            bad.append(token)
    result = dict(mismatches=sorted(bad), max_xy_m=max_xy, max_heading_rad=max_yaw,
                  count=len(tokens), exact=exact)
    require(not bad, f"DP native first-frame mismatches: {result}")
    return result
