"""Evaluate the final B1024 EMA on the three archived planners' original navtest starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sqlite3
import sys


# Published B512 R2m endpoints on a 0..100 scale (rounded to four decimals).
B512 = {"AUGUSTUS-SFT": (90.5970, 90.3115), "SimWAM-IL": (90.3077, 89.9918),
        "DiffusionDrive": (88.0337, 89.1450)}
TOTAL = 12146
TOKEN_DIGEST = "8d42fef68542f095d0e03894fdaf38babfdc89f3fd7cdc26080c3a6009cb4108"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_score(value):
    return type(value) in (int, float) and 0 <= value <= 1


def strong_starts(path, expected_tokens, name):
    """Import only K0. Accept one JSONL or the parent of part-*/scenes.jsonl."""
    import numpy as np
    path = Path(path)
    paths = sorted(path.glob("part-*/scenes.jsonl")) if path.is_dir() else [path]
    if not paths:
        raise ValueError(f"No per-token trajectories at {path}")
    records, hashes = {}, {}
    for source in paths:
        with source.open("rb") as stream:
            digest = hashlib.sha256()
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                token = row["token"]
                if token in records or token not in expected_tokens or row.get("valid", True) is not True:
                    raise ValueError(f"{name}: duplicate, unknown, or invalid token {token}")
                values = np.asarray(row["trajectories"]["0"])
                if values.dtype.kind not in "fiu" or values.shape != (8, 3) or not np.isfinite(values).all():
                    raise ValueError(f"{name}/{token}: expected finite K0 poses [8,3]")
                dtype = row.get("trajectory_dtype")
                if dtype is None:
                    dtype = "float32" if np.array_equal(values, values.astype("float32")) else "float64"
                if dtype not in ("float32", "float64") or not np.array_equal(values, values.astype(dtype)):
                    raise ValueError(f"{name}/{token}: declared dtype loses saved K0 precision")
                metrics = row["metrics"]["0"]
                if not valid_score(metrics["score"]):
                    raise ValueError(f"{name}/{token}: expected original K0 score on 0..1 scale")
                records[token] = {"poses": values.tolist(), "dtype": dtype, "metrics": metrics,
                                  "log": row.get("log", row.get("log_name"))}
        hashes[str(source.resolve())] = digest.hexdigest()
    if records.keys() != expected_tokens:
        raise ValueError(f"{name}: original starts cover {len(records)}/{len(expected_tokens)} tokens")
    return records, hashes


def check_k0(name, scores):
    value = 100 * math.fsum(scores) / len(scores)
    if abs(value - B512[name][0]) > 0.00005001:
        raise ValueError(f"{name}: K0 {value:.6f} differs from the archived {B512[name][0]:.4f}")
    return value


def inputs(args, base):
    from score_function.navsim_chainflow.cross_dd import sources
    dd, control, previous = sources(base)
    tokens = sorted(dd)
    digest = hashlib.sha256("\n".join(tokens).encode()).hexdigest()
    if len(tokens) != TOTAL or digest != TOKEN_DIGEST or set(control) != set(tokens):
        raise ValueError("DD and frozen-condition references must cover canonical navtest")
    expected = set(tokens)
    origins = {"DiffusionDrive": {t: {"poses": row["trajectories"]["0"], "dtype": "float32",
                                      "metrics": row["metrics"]["0"], "log": row["log"]}
                                  for t, row in dd.items()}}
    hashes = {}
    for name, path in (("AUGUSTUS-SFT", args.augustus_starts), ("SimWAM-IL", args.simwam_starts)):
        origins[name], hashes[name] = strong_starts(path, expected, name)
    rows = {}
    for t in tokens:
        ref = control[t]
        starts = {name: by_token[t] for name, by_token in origins.items()}
        if any(s["log"] is not None and s["log"] != ref["log"] for s in starts.values()):
            raise ValueError(f"Starts refer to different logs for {t}")
        rows[t] = (ref["log"], ref["condition_sha256"], ref["metric_cache_sha256"], starts)
    for name, by_token in origins.items():
        print(f"{name}: {len(tokens)} saved starts; K0 {check_k0(name, [r['metrics']['score'] for r in by_token.values()]):.4f}", flush=True)
    return rows, hashes, previous["protocol"]["execution_identity"]


def verified_checkpoint(training):
    run = read_json(training / "run.json")
    done = read_json(training / "TRAINING_COMPLETE.json")
    final = training / "final_ema.pt"
    cfg = run["config"]
    recipe = read_json(Path(__file__).resolve().parents[1] / "docs/handoff/navsim_r2m"
                       / "navsim_chainflow_b1024_e200_R2m.json")
    if any(cfg.get(key) != value for key, value in recipe.items() if key != "model") or any(
            cfg["model"].get(key) != value for key, value in recipe["model"].items()):
        raise ValueError("Checkpoint configuration differs from the B1024 R2m recipe")
    if run["protocol"]["cache_fingerprint"] != "e368b246ad46eb8bb3003711cf20dd9cca82e34a1249e4cc20eedc5b8d2ee878":
        raise ValueError("Checkpoint training data differs from the original condition cache")
    if (not run.get("signature") or done["signature"] != run["signature"] or done["epochs"] != 200
            or run["global_batch"] != 1024 or run["updates_per_epoch"] != 83
            or run["planned_optimizer_updates"] != 16600 or done["final_ema_sha256"] != file_hash(final)):
        raise ValueError("Expected the completed B1024 / 16,600-update final EMA")
    return final, done["final_ema_sha256"]


def evaluate_shard(index, args, base, runtime_math, rows, ckpt):
    import torch
    from score_function.navsim_chainflow import evaluate as cf
    from score_function.navsim_chainflow.dd_checkpoint_matrix import matching_math
    from score_function.navsim_chainflow.native import activate_devkit, encode_scene, load_agent, make_scene_loader
    from score_function.navsim_chainflow.runtime import ChainFlowRefiner
    from score_function.navsim_chainflow.assets import lock
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    root = activate_devkit(base["devkit_root"])
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    device = f"cuda:{index}"
    cf.apply_cuda_budget(device)
    torch.set_num_threads(1)
    torch.manual_seed(base["seed"])
    matching_math(cf.execution_identity(device), runtime_math)
    if cf.scoring_identity(root) != base["scoring_identity"]:
        raise ValueError("PDM scorer differs from the reference")
    agent = load_agent(root, base["checkpoint"], base["backbone"], base["vlm_cache"], device)
    refiner = ChainFlowRefiner.from_checkpoint(ckpt, device)
    refiner.require_conditioner(agent._score_bridge_identity)
    if agent._score_bridge_identity != base["native_identity"] or (refiner.sigma, refiner.gamma) != (0.1, 0.1):
        raise ValueError("Unexpected conditioner, sigma or gamma")
    loader = make_scene_loader(base["data_root"], root, "navtest")
    cfg = OmegaConf.load(root / "navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml")
    simulator, scorer = instantiate(cfg.simulator), instantiate(cfg.scorer)
    if simulator.proposal_sampling != scorer.proposal_sampling:
        raise ValueError("NAVSIM simulator/scorer horizon mismatch")

    class AllNodeMetricCache(MetricCacheLoader):
        _load_metric_cache_paths = staticmethod(cf.metric_index)

    metric_root = Path(base["metric_cache"])
    paths = cf.metric_index(metric_root)
    cache = AllNodeMetricCache(metric_root)
    # A transaction commits every three-planner scene together. A retry skips
    # exactly the completed tokens for the request that owns this output.
    with lock(args.output / f"shard-{index}.lock"), sqlite3.connect(args.output / f"shard-{index}.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS scenes (token TEXT PRIMARY KEY, results TEXT NOT NULL)")
        completed = {r[0] for r in db.execute("SELECT token FROM scenes")}
        if not completed <= rows.keys():
            raise ValueError("Unexpected token in resumed shard")
        for token, (log, condition_sha, metric_sha, starts) in rows.items():
            if token in completed:
                continue
            scene = loader.get_scene_from_token(token)
            meta = scene.scene_metadata
            if (meta.initial_token, meta.log_name) != (token, log) or file_hash(paths[token]) != metric_sha:
                raise ValueError(f"Scene or metric cache differs for {token}")
            cond = encode_scene(agent, scene, device)
            if cf.condition_digest(cond) != condition_sha:
                raise ValueError(f"Frozen ChainFlow conditions differ for {token}")
            metric = cache.get_from_token(token)

            def score(poses):
                return asdict(pdm_score(metric, Trajectory(poses), simulator.proposal_sampling, simulator, scorer))

            results = {}
            for name, start in starts.items():
                raw = torch.tensor(start["poses"], dtype=getattr(torch, start["dtype"]), device=device)[None]
                replay = score(raw[0].cpu().numpy())
                for key, value in start["metrics"].items():
                    if key in replay and (not valid_score(value) or not math.isclose(replay[key], value, abs_tol=1e-9, rel_tol=0)):
                        raise ValueError(f"{name}/{token}: K0 replay mismatch in {key}")
                trajectories, metrics, _, _ = cf.score_arms(raw, cond, [0, 20], refiner, score, device, .1, replay)
                if not all(valid_score(v) for arm in metrics.values() for v in arm.values()):
                    raise ValueError(f"{name}/{token}: invalid metrics")
                results[name] = {"k0": metrics["0"], "k20": metrics["20"], "k20_trajectory": trajectories["20"]}
            db.execute("INSERT INTO scenes VALUES (?,?)", (token, json.dumps(results, allow_nan=False)))
            db.commit()
            completed.add(token)
            if len(completed) % 100 == 0:
                print(f"shard {index}: {len(completed)}/{len(rows)}", flush=True)


def summarize(output, tokens, workers):
    result = {name: [] for name in B512}
    for index in range(workers):
        expected = set(tokens[index::workers])
        with sqlite3.connect(f"file:{output}/shard-{index}.sqlite?mode=ro", uri=True) as db:
            for token, raw in db.execute("SELECT token, results FROM scenes ORDER BY token"):
                expected.remove(token)
                row = json.loads(raw)
                if row.keys() != B512.keys():
                    raise ValueError(f"Missing or unexpected planner for {token}")
                for name, arm in row.items():
                    pair = (arm["k0"]["score"], arm["k20"]["score"])
                    if not all(valid_score(v) for v in pair):
                        raise ValueError(f"Invalid score for {name}/{token}")
                    result[name].append(pair)
        if expected:
            raise ValueError(f"Shard {index} is missing {len(expected)} scenes")
    report = {}
    for name, pairs in result.items():
        k0 = check_k0(name, [p[0] for p in pairs])
        k20 = 100 * math.fsum(p[1] for p in pairs) / len(pairs)
        report[name] = {"k0": k0, "k20": k20, "delta_vs_k0": k20 - k0,
                        "b512_k20_reported": B512[name][1], "delta_vs_b512_k20": k20 - B512[name][1]}
    return {"count": len(tokens), "score_scale": "0..100", "planners": report}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/home/data/wyk"))
    p.add_argument("--augustus-starts", type=Path, required=True)
    p.add_argument("--simwam-starts", type=Path, required=True)
    p.add_argument("--runtime-repo", type=Path)
    p.add_argument("--base-request", type=Path)
    p.add_argument("--training", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=8)
    p.add_argument("--check-inputs", action="store_true", help="Verify archived inputs and canonical K0 before training")
    args = p.parse_args(argv)
    args.root = args.root.expanduser().resolve()
    exp = args.root / "dataset/navsim/exp"
    args.runtime_repo = (args.runtime_repo or args.root / "Score_Function_NAVSIM_ChainFlow_DDTransfer").resolve()
    args.base_request = (args.base_request or exp / "chainflow_score_b64_e40_sweep_dd_k20/request.json").resolve()
    args.training = (args.training or exp / "chainflow_score_b1024_e200_R2m").resolve()
    args.output = (args.output or exp / "chainflow_score_b1024_e200_R2m_eval").resolve()
    base = read_json(args.base_request)["base"]
    sys.path[:0] = [str(args.runtime_repo), str(args.runtime_repo / "score_function"), base["devkit_root"],
                    str(args.root / "nuplan-devkit")]
    if not (args.runtime_repo / "score_function/navsim_chainflow/dd_checkpoint_matrix.py").is_file():
        raise ValueError(f"Expected the operational DDTransfer worktree at {args.runtime_repo}")
    os.environ.update(OPENSCENE_DATA_ROOT=base["data_root"], NAVSIM_DEVKIT_ROOT=base["devkit_root"],
                      NAVSIM_EXP_ROOT=str(exp), NAVSIM_METRIC_CACHE_ROOT=str(Path(base["metric_cache"]).parent),
                      NUPLAN_MAPS_ROOT=str(args.root / "dataset/nuplan/maps"), NUPLAN_MAP_VERSION="nuplan-maps-v1.0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CHAINFLOW_ENABLE_RAY="0")
    os.environ.setdefault("CF_CUDA_MEMORY_GB", "12")
    from score_function.navsim_chainflow.assets import atomic_json, lock
    rows, hashes, runtime_math = inputs(args, base)
    if args.check_inputs:
        return
    ckpt, digest = verified_checkpoint(args.training)
    tokens = sorted(rows)
    source_files = ("navsim_chainflow/runtime.py", "navsim_chainflow/model.py", "navsim_chainflow/evaluate.py",
                    "navsim_chainflow/native.py", "navsim_chainflow/dd_checkpoint_matrix.py",
                    "navsim_dd/runtime.py", "model/score_branch.py", "utils/normalizer.py")
    source = {name: file_hash(args.runtime_repo / "score_function" / name) for name in source_files}
    request = dict(schema="navsim-r2m-b1024-k20-v1", base_request=str(args.base_request),
                   base_request_sha256=file_hash(args.base_request), strong_inputs_sha256=hashes,
                   evaluator_sha256=file_hash(__file__), runtime_source_sha256=source, runtime_repo=str(args.runtime_repo),
                   final_ema=str(ckpt), final_ema_sha256=digest, workers=args.workers, ks=[0, 20], seed=20260922)
    with lock(args.output / ".eval.lock"):
        path = args.output / "request.json"
        if path.exists():
            if read_json(path) != request:
                raise ValueError("Output belongs to another evaluation request")
        elif any(f.name != ".eval.lock" for f in args.output.iterdir()):
            raise ValueError("Select a dedicated evaluation output directory")
        else:
            atomic_json(path, request)
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(evaluate_shard, i, args, base, runtime_math,
                                {t: rows[t] for t in tokens[i::args.workers]}, ckpt) for i in range(args.workers)]
            for job in jobs:
                job.result()
        summary = summarize(args.output, tokens, args.workers)
        atomic_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
