"""Job construction and read-only validation. The 520-only original remains untouched."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import fd_matrix as m
from fd_jobs import read, require, check_config, score_method
from fd_metrics import evaluate

MASTERS = (520, 10520, 20520, 30520, 40520)
CELLS = ("random_NR", "hard_NR", "hard_R", "random_R", "val_NR", "val_R")
SPEED = {"gated": 1.5, "ungated": 0.0}
SEED = 20260922


def variant(assets, arm):
    if arm == "k0":
        return assets, 0
    return dict(assets, min_speed_mps=SPEED[arm]), 20


def config(entry, database, out, key, cohort, assets, arm, seed, budget, smoke):
    model, k = variant(assets, arm)
    require(seed in MASTERS and m.raw.SEED == SEED and assets["native_4s"], "Bad seed or horizon")
    job = m.make_job(entry, database, out, key, cohort, k, model, budget, smoke)
    planner = job["planner"]["flow_drive"]
    planner.update(_target_="seed_planner.SeedScore" if k else "seed_planner.SeedRaw", sampler_master=seed)
    meta = dict(m.protocol(key, cohort, model, k, smoke), sampler_master=seed, arm=arm,
                sampler_seed=f"{seed} + iteration", versions=assets["versions"],
                checkpoint=assets["checkpoint"], budget="sequential" if smoke else budget)
    require(job["seed"] == meta["seed"] == SEED, "Only the sampler seed may vary")
    return job, meta


def audit(out, tokens, meta):
    files = list((out / "audit").glob("*.json"))
    require({p.stem for p in files} == set(tokens), f"Missing or extra first frames: {out}")
    raw, frames, skipped = {}, 0, 0
    k20 = meta["arm"] != "k0"
    for path in files:
        row = read(path)
        expect = dict(token=path.stem, seed=meta["sampler_master"], checkpoint_blob=m.raw.BLOB,
                      post_mode=0, poses=40, states=41, steps=8)
        require(all(row.get(k) == v for k, v in expect.items()), f"Wrong sampler audit: {path}")
        h = raw[path.stem] = row["xy_yaw_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", h), f"Invalid forecast hash: {path}")
        if not k20:
            require(not any(x in row for x in ("score_steps", "score_hashes", "gated", "final_sha256")),
                    f"Non-native K0: {path}")
            continue
        speed, gate = row["speed_mps"], row["gated"]
        n, s = row["frames"], row["skipped"]
        threshold = SPEED[meta["arm"]]
        require(row["score_grid"] == "native40" and row["score_hashes"] == meta["score_hashes"]
                and row["score_conv"] == meta["refinement"]["score_conv"]
                and row["min_speed_mps"] == threshold and 0 <= speed < math.inf
                and type(gate) is bool and gate == (speed < threshold)
                and row["score_steps"] == (0 if gate else 20)
                and re.fullmatch("[0-9a-f]{64}", row["final_sha256"])
                and (not gate or h == row["final_sha256"])
                and type(n) is int and type(s) is int and 0 < n < 10000
                and int(gate) <= s <= n - int(not gate) and (threshold or s == 0),
                f"Incorrect K20 configuration, bypass or frame counts: {path}")
        frames += n
        skipped += s
    if k20:
        require(frames > 0 and (skipped < frames or meta["stage"] == "smoke"), f"No active frames: {out}")
    return raw, (dict(frames=frames, skipped=skipped, skip_rate=skipped/frames) if k20 else {})


def validate(out, job, meta, cohort, receipt):
    import yaml
    recorded = read(out / "protocol.json")
    require(all(recorded.get(k) == v for k, v in meta.items()), f"Protocol mismatch at {out}")
    k = 0 if meta["arm"] == "k0" else 20
    check_config(out, job, cohort, k)
    saved = yaml.safe_load((out / "launch/config.yaml").read_text())
    require(job["planner"] == saved["planner"] and saved["scenario_filter"] == cohort["filter"],
            f"Changed master, planner settings or cohort: {out}")
    for field in ("number_of_gpus_allocated_per_simulation", "number_of_cpus_allocated_per_simulation"):
        require(saved.get(field) == job.get(field), f"Changed {field}: {out}")
    require(saved.get("worker", {}).get("threads_per_node") == job.get("worker", {}).get("threads_per_node"),
            f"Wrong thread limit at {out}")
    info = evaluate(out, meta["mode"], meta["tokens"], meta["planner"])
    require(info["pairs"] == cohort["pairs"], f"Log/token identities differ: {out}")
    hashes, counts = audit(out, meta["tokens"], meta)
    info.update(split=meta["split"], stage=meta["stage"], checkpoint_sha256=meta["checkpoint_sha256"],
                sampler_master=meta["sampler_master"], arm=meta["arm"], **counts)
    if meta["stage"] == "smoke" and k:
        from fd_conv_check import check_result
        check_result(read(out / "conv_check.json"))
    # Digest the individual scores too, so a changed report with the same mean cannot pass resume.
    result = dict(m.compact(info), content_sha256=hashlib.sha256(json.dumps(
        [info["details"], hashes], sort_keys=True, allow_nan=False).encode()).hexdigest())
    if receipt:
        require(read(out / "result.json") == result, f"Stale or changed result: {out}")
    else:
        m.write(out / "result.json", result)
    return out, info, hashes


def original_grid(a, old_plan, assets, entry):
    """Bind to the actual archived grid and validate all 12 K20 reports before spending GPU time."""
    inputs = old_plan["inputs"]
    old = a.experiment / "flowdrive_k20"
    require(inputs["assets"] == assets and inputs["seed"] == SEED
            and inputs["flowdrive"] == m.raw.REVISION, "FlowDrive, runtime or original EMA mismatch")
    require(set(old_plan["paths"]) == {f"{arm}/{k}" for k in CELLS for arm in SPEED},
            "Expected the complete 12-job FlowDrive plan")
    import fd_cohorts
    summary = read(old / "summary.json")
    cache, cohorts, databases = {}, {}, {}
    for key in CELLS:
        split, mode = key.split("_")
        db = databases[key] = Path(inputs["databases"][key])
        require(db.is_dir(), f"Missing original database: {db}")
        for arm in SPEED:
            out = Path(old_plan["paths"][arm + "/" + key]).resolve(strict=True)
            require((old / arm / key / "k20") in out.parents, f"Unexpected archived path: {out}")
            if key not in cohorts:
                # Derive the exact log/token set from verified 4 s runs, even for random.
                c = fd_cohorts._read_reference(out, split, fd_cohorts._filter(split))
                require(hashlib.sha256(json.dumps(c["pairs"]).encode()).hexdigest()
                        == inputs["pairs_sha256"][key], f"Original cohort changed: {key}")
                cohorts[key] = c
            model, k = variant(assets, arm)
            require(inputs["methods"][arm] == score_method(model), f"Wrong original method: {arm}")
            cfg = m.make_job(entry, db, out, key, cohorts[key], k, model, old_plan["budget"])
            info, hashes = m.validate(out, cfg, key, cohorts[key], model, k, receipt=True)
            require(math.isclose(summary[key][arm], info["score"], abs_tol=1e-6),
                    f"Original summary mismatch: {arm}/{key}")
            cache[key, MASTERS[0], arm] = (out, info, hashes)
        other = split + "_NR"
        if other in cohorts:
            require(cohorts[other]["pairs"] == cohorts[key]["pairs"], f"NR/R mismatch: {split}")
        print(f"Checked original 520 | {key} | {len(cohorts[key]['pairs'])} scenes")
    return cache, cohorts, databases
