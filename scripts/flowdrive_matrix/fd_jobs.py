"""nuPlan job construction and closed-loop validation, including read-only Hard reuse."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

from fd_cohorts import SPLITS
from fd_metrics import evaluate, CHALLENGE, PLANNERS
import launch as raw

SEED = 20260922
METHOD = dict(steps=20, gamma=0.1, sigma=0.1, heading_projection=True,
              min_speed_mps=1.5, speed_horizon_steps=10, speed_gate_mode="all",
              min_progress_ratio=0.0, near_horizon_ramp_steps=0, score_grid="prefix40",
              score_conv="dilated_cudnn_fp32_v1")
SIM_KEYS = ("ego_controller", "observation", "simulation_time_controller",
            "simulation_history_buffer_duration", "simulation_metric")


def read(path):
    return json.loads(Path(path).read_text())


def require(test, message):
    if not test:
        raise ValueError(message)


def score_method(assets):
    threshold = assets.get("min_speed_mps", METHOD["min_speed_mps"])
    require(type(threshold) in (int, float) and threshold in (0.0, 1.5), "Unsupported speed gate")
    return dict(METHOD, min_speed_mps=float(threshold),
                score_grid="native40" if assets.get("native_4s") else "prefix40")


def resources(gpus, per_gpu, cpu_limit):
    require(per_gpu in (1, 2, 4, 8) and gpus > 0 and cpu_limit >= 2, "Bad worker budget")
    threads = min(120, gpus * 15, 2 * gpus * per_gpu, cpu_limit)
    return dict(gpu=1 / per_gpu, threads=threads, builder=min(16, 2*gpus, threads),
                cpu=2, callbacks=4, max_concurrent=min(threads // 2, gpus * per_gpu))


def planner(out, assets, k):
    p = dict(_target_="fd_planner.FlowDriveRaw", _convert_="all", post_mode=0,
             checkpoint=assets["checkpoint"], audit_dir=str(out / "audit"))
    if k == 20:
        p.update(_target_="fd_scored.FlowDriveScore", score_config=assets["config"],
                 score_checkpoint=assets["weights"], score_hashes=assets["hashes"])
        if assets.get("native_4s"):
            p["native_4s"] = True
        if "min_speed_mps" in assets:
            p["min_speed_mps"] = score_method(assets)["min_speed_mps"]
    return {"flow_drive": p}


def make_job(entry, database, out, key, cohort, k, assets, budget, smoke=False):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    split, mode = key.split("_")
    challenge = CHALLENGE[mode]
    builder = "nuplan" if split == "val" else "nuplan_challenge"
    worker = "sequential" if smoke else "ray_distributed"
    with initialize_config_dir(config_dir=str(entry.parent / "config/simulation")):
        cfg = compose(config_name="default_simulation", overrides=[
            f"+simulation={challenge}", f"scenario_builder={builder}", f"worker={worker}"])
        cfg.output_dir = str(out)
        cfg.seed = SEED
        cfg.scenario_builder.data_root = str(database)
        cfg.scenario_builder.max_workers = 1 if smoke else budget["builder"]
        if not smoke:
            cfg.worker.threads_per_node = budget["threads"]
        job = OmegaConf.to_container(cfg, resolve=True)
    target = {"NR": ".TracksObservation", "R": ".IDMAgents"}[mode]
    require(job["job_name"] == challenge and job["observation"]["_target_"].endswith(target)
            and [a.get("challenge_name") for a in job["metric_aggregator"].values()] == [challenge],
            f"Incorrect closed-loop challenge: {key}")
    job.update(scenario_filter=cohort["filter"], planner=planner(out, assets, k),
               number_of_gpus_allocated_per_simulation=1.0 if smoke else budget["gpu"],
               number_of_cpus_allocated_per_simulation=1 if smoke else budget["cpu"],
               run_metric=True, exit_on_failure=True, distributed_mode="SINGLE_NODE",
               disable_callback_parallelization=True, max_callback_workers=2 if smoke else budget["callbacks"],
               hydra={"run": {"dir": "${output_dir}"}, "output_subdir": "${output_dir}/code/hydra"})
    if k == 20 and smoke:
        job["planner"]["flow_drive"]["verify_convolutions"] = True
    return job


def hard_candidates(exp, mode, specified=None):
    # Prefer the most recently launched *completed* run, independently per mode.
    parents = [specified] if specified else sorted((exp / "flowdrive_k0").glob("*"), reverse=True)
    for parent in parents:
        run = parent / "full" / CHALLENGE[mode] / "test14-hard"
        if (run / "result.json").is_file():
            yield run.resolve()


def protocol(key, cohort, assets, k, smoke):
    split, mode = key.split("_")
    return dict(split=SPLITS[split][0], mode=mode, stage="smoke" if smoke else "full",
                planner=PLANNERS[int(k == 20)], seed=SEED, post_mode=0, flow_steps=8,
                sampler_seed="520 + iteration", horizon_s=4, checkpoint_blob=raw.BLOB,
                checkpoint_sha256=assets["checkpoint_sha256"], upstream=raw.REVISION,
                tokens=cohort["filter"]["scenario_tokens"],
                **(dict(score_hashes=assets["hashes"], refinement=score_method(assets)) if k else {}))


def check_config(out, expected, cohort, k):
    import yaml
    saved = yaml.safe_load((out / "launch/config.yaml").read_text())
    for name in SIM_KEYS + ("seed", "job_name", "run_metric"):
        require(saved[name] == expected[name], f"{out}: changed {name}")
    for name in ("data_root", "map_root", "map_version", "scenario_mapping", "db_files"):
        require(saved["scenario_builder"].get(name) == expected["scenario_builder"].get(name),
                f"{out}: changed scenario_builder.{name}")
    def aggregator(cfg):
        return {name: {k: v for k, v in item.items() if k not in ("aggregator_save_path", "file_name")}
                for name, item in cfg["metric_aggregator"].items()}
    require(aggregator(saved) == aggregator(expected), f"{out}: different scoring settings")
    factory = saved["planner"]
    require(list(factory) == ["flow_drive"], f"{out}: unexpected planner")
    if k:
        require(factory["flow_drive"].get("native_4s", False) is
                expected["planner"]["flow_drive"].get("native_4s", False), f"{out}: wrong Score horizon")
        threshold = expected["planner"]["flow_drive"].get("min_speed_mps")
        saved_speed = factory["flow_drive"].get("min_speed_mps")
        require((saved_speed is None and threshold is None) or
                (type(saved_speed) in (int, float) and saved_speed == threshold),
                f"{out}: wrong speed gate in planner")
    for name in ("_target_", "post_mode") + (("score_hashes",) if k else ()):
        require(factory["flow_drive"][name] == expected["planner"]["flow_drive"][name],
                f"{out}: planner mismatch {name}")
    tokens = saved["scenario_filter"]["scenario_tokens"]
    require(sorted(tokens) == sorted(cohort["filter"]["scenario_tokens"]),
            f"{out}: wrong tokens in launcher YAML")


def validate(out, expected_job, key, cohort, assets, k, *, smoke=False, receipt=False):
    """Re-read the original outputs, including when resuming. Do not trust a cached score."""
    meta = read(out / "protocol.json")
    for field, value in protocol(key, cohort, assets, k, smoke).items():
        if field == "tokens":
            require(sorted(meta[field]) == sorted(value), f"{out}: token manifest mismatch")
        else:
            require(meta.get(field) == value, f"{out}: mismatched protocol field {field}")
    check_config(out, expected_job, cohort, k)
    digests = raw.audit(out, meta["tokens"])
    info = evaluate(out, meta["mode"], meta["tokens"], meta["planner"])
    require(info["pairs"] == cohort["pairs"], f"{out}: log/token identity differs from archive")
    if receipt:
        previous = read(out / "result.json")
        require(previous["failures"] == 0 and previous["pairs"] == info["pairs"]
                and previous["matched_scenarios"] == len(info["pairs"])
                and previous["checkpoint_sha256"] == assets["checkpoint_sha256"]
                and math.isclose(previous["score"], info["score"], abs_tol=1e-6),
                f"{out}: original result does not match the real report")
    if k:
        frames = skipped = 0
        method = score_method(assets)
        threshold = method["min_speed_mps"]
        for token in digests:
            row = read(out / "audit" / f"{token}.json")
            gated = row["gated"]
            require(row.get("score_grid", "prefix40") == method["score_grid"],
                    f"{out}: wrong Score grid")
            if "min_speed_mps" in assets or "min_speed_mps" in row:
                require(type(row.get("min_speed_mps")) in (int, float) and row["min_speed_mps"] == threshold,
                        f"{out}: wrong audited speed gate for {token}")
            require(row.get("score_conv") == METHOD["score_conv"], f"{out}: wrong Score kernel version")
            require(type(gated) is bool and row["score_hashes"] == assets["hashes"]
                    and row["score_steps"] == (0 if gated else 20)
                    and re.fullmatch("[0-9a-f]{64}", row["final_sha256"])
                    and type(row.get("speed_mps")) in (int, float) and 0 <= row["speed_mps"] < math.inf
                    and (row["speed_mps"] < threshold) == gated
                    and (not gated or row["final_sha256"] == digests[token])
                    and type(row["frames"]) is int and type(row["skipped"]) is int
                    and (threshold > 0 or row["skipped"] == 0)
                    and row["frames"] > 0 and int(gated) <= row["skipped"] <= row["frames"] - int(not gated),
                    f"{out}: invalid K20 audit for {token}")
            frames += row["frames"]
            skipped += row["skipped"]
        require(skipped < frames or smoke, f"{out}: no active K20 frames")
        info.update(frames=frames, skipped=skipped, skip_rate=skipped/frames)
    info.update(checkpoint_sha256=assets["checkpoint_sha256"], split=meta["split"], stage=meta["stage"])
    return info, digests
