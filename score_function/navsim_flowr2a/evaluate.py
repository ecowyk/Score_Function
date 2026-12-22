"""Replay archived DD and TrajDiff K0 on NAVSIM v1 and evaluate one frozen K20 refiner."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from score_function.navsim_chainflow.assets import atomic_json, lock, sha256
from score_function.navsim_chainflow.evaluate import (
    METRICS,
    NAVTEST_TOKEN_DIGEST,
    TOTAL,
    digest_tokens,
    execution_identity,
    metric_index,
    scoring_identity,
)
from score_function.utils.train_utils import fingerprint, read_json

# NAVSIM v1 navtest, 0..100, as reported in e8fd7c5:docs/handoff/navsim_r2m/README.md.
REFERENCE = {"DiffusionDrive": (88.0337, 89.1450), "TrajDiff": (88.6378, 89.4017)}
FLAGS = {"DiffusionDrive": "dd", "TrajDiff": "trajdiff"}


def check_k0(name, scores):
    mean = 100 * math.fsum(scores) / len(scores)
    if not math.isclose(mean, REFERENCE[name][0], rel_tol=0.0, abs_tol=0.00005001):
        raise ValueError(f"{name} K0 {mean:.6f} differs from {REFERENCE[name][0]:.4f}")
    return mean


def start_record(row):
    """Read only the original K0, retaining the saved precision and available submetrics."""
    token = row["token"]
    if not isinstance(token, str) or row.get("valid", True) is not True:
        raise ValueError(f"Invalid K0 token or validity flag: {token}")
    if "trajectories" in row:
        poses, metrics = row["trajectories"]["0"], row["metrics"]["0"]
    elif "k0" in row and isinstance(row["k0"], dict):
        k0 = row["k0"]
        poses, metrics = k0.get("poses", k0.get("trajectory")), k0.get("metrics", k0)
    else:
        poses, metrics = row["k0_trajectory"], row["k0_metrics"]
    values = np.asarray(poses)
    if values.shape != (8, 3) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError(f"{token}: K0 must contain eight finite [x,y,yaw] poses")
    dtype = row.get("trajectory_dtype") or (
        "float32" if np.array_equal(values, values.astype("float32")) else "float64"
    )
    if dtype not in ("float32", "float64") or not np.array_equal(values, values.astype(dtype)):
        raise ValueError(f"{token}: K0 loses precision as {dtype}")
    metrics = {k: metrics[k] for k in METRICS if k in metrics}
    if "score" not in metrics or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in metrics.values()):
        raise ValueError(f"{token}: expected original K0 score on 0..1 scale")
    return {
        "poses": values.astype(dtype),
        "metrics": metrics,
        "log": row.get("log", row.get("log_name")),
        "metric_hash": row.get("metric_cache_sha256"),
    }


def read_starts(name, source):
    source = source.expanduser().resolve()
    if source.suffix == ".txt" and source.is_file():
        source = Path(source.read_text().strip()).expanduser().resolve()
    if source.is_dir():
        paths = sorted(source.glob("part-*/scenes.jsonl")) or [source / "scenes.jsonl"]
    else:
        paths = [source]
    records, hashes = {}, {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                token = row["token"]
                if token in records:
                    raise ValueError(f"{name}: duplicate K0 token {token}")
                records[token] = start_record(row)
        hashes[str(path)] = digest.hexdigest()
    if len(records) != TOTAL or digest_tokens(sorted(records)) != NAVTEST_TOKEN_DIGEST:
        raise ValueError(f"{name}: expected canonical {TOTAL} navtest tokens, found {len(records)}")
    mean = check_k0(name, [r["metrics"]["score"] for r in records.values()])
    return records, {"source": str(source), "files": hashes, "k0": mean}


def candidates(root, name):
    """Prefer the recorded DD source. Avoid descending into large sensor or metric caches."""
    if name == "DiffusionDrive":
        for run in ("dd_transfer_sweep/R2m_dd_matrix", "chainflow_score_b64_e40_sweep_dd_k20"):
            path = root / run / "request.json"
            if path.is_file():
                try:
                    yield Path(read_json(path)["base"]["dd_source"])
                except (KeyError, TypeError, ValueError):
                    pass
        yield from sorted(root.glob("dd_score*eval_latest.txt"))
    pattern = r"diffusion[ -]?drive|diffdrive|\bdd\b" if name == "DiffusionDrive" else r"traj[. -]?diff|trajbev"

    def related(label):
        return re.search(pattern, label.lower().replace("_", " "))

    roots = [root / "e2e_baselines"]
    roots.extend(
        sorted(p for p in root.iterdir() if related(p.name) and p.is_dir() and "cache" not in p.name.lower())
    )
    for base in roots:
        for directory, dirs, files in os.walk(base):
            current = Path(directory)
            rel = current.relative_to(root)
            dirs[:] = sorted(
                d
                for d in dirs
                if len(rel.parts) < 8
                and not d.startswith((".", "part-"))
                and not any(s in d.lower() for s in ("cache", "sensor_blobs", "navsim_logs", "vlm"))
            )
            if related(str(rel)) and ("scenes.jsonl" in files or next(current.glob("part-*/scenes.jsonl"), None)):
                yield current
            for f in sorted(files):
                if f.endswith(".jsonl") and "k0" in f.lower() and related(str(rel / f)):
                    yield current / f


def resolve_starts(root, name, explicit=None):
    if explicit:
        return read_starts(name, explicit)
    errors, seen = [], set()
    for path in candidates(root, name):
        if path in seen:
            continue
        seen.add(path)
        try:
            return read_starts(name, path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{path}: {exc}")
    raise ValueError(
        f"No compatible {name} archive under {root}. "
        f"Set --{FLAGS[name]}-starts to the K0 JSONL or sharded run directory. " + " | ".join(errors[:4])
    )


def make_scorer(args):
    """Isolate NAVSIM v1 from the FlowR2A feature extraction environment."""
    root = args.devkit_root
    sys.path.insert(0, str(root))
    os.environ.update(
        NAVSIM_DEVKIT_ROOT=str(root),
        NAVSIM_EXP_ROOT=str(args.exp_root),
        NAVSIM_METRIC_CACHE_ROOT=str(args.metric_cache.parent),
    )
    import navsim

    if root not in Path(navsim.__file__).resolve().parents:
        raise ValueError(f"Unexpected navsim import: {navsim.__file__}, expected {root}")
    from hydra.utils import instantiate
    from navsim.common.dataclasses import Trajectory
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.evaluate.pdm_score import pdm_score
    from omegaconf import OmegaConf

    class AllNodeMetricCache(MetricCacheLoader):
        _load_metric_cache_paths = staticmethod(metric_index)

    cache = AllNodeMetricCache(args.metric_cache)
    cfg = OmegaConf.load(root / "navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml")
    simulator, scorer = instantiate(cfg.simulator), instantiate(cfg.scorer)
    if simulator.proposal_sampling != scorer.proposal_sampling:
        raise ValueError("NAVSIM simulator/scorer horizon mismatch")

    def score(metric, poses):
        result = pdm_score(metric, Trajectory(poses), simulator.proposal_sampling, simulator, scorer)
        metrics = {k: float(v) for k, v in asdict(result).items()}
        if metrics.keys() != METRICS or not all(0 <= v <= 1 for v in metrics.values()):
            raise ValueError(f"Unexpected NAVSIM v1 metrics: {metrics}")
        return metrics

    return cache, score


def replay(token, starts, cache, score):
    """Verify against the same metric file and simulator before allowing refinement."""
    path = cache.metric_cache_paths[token]
    digest = sha256(path)
    metric = cache.get_from_token(token)
    results = {}
    for name, start in starts.items():
        if start["metric_hash"] is not None and start["metric_hash"] != digest:
            raise ValueError(f"{name}/{token}: metric cache changed")
        baseline = score(metric, start["poses"].copy())
        for key, expected in start["metrics"].items():
            if not math.isclose(baseline[key], expected, abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"{name}/{token}: K0 replay mismatch in {key}: {baseline[key]} vs {expected}")
        results[name] = {"k0": baseline}
    return metric, digest, results


def bind(path, value):
    if path.is_file():
        if read_json(path) != value:
            raise ValueError(f"Request differs from {path}. Use the same inputs or a new output directory.")
    else:
        atomic_json(path, value)


def check_inputs(args):
    path = args.output / "inputs.json"
    previous = read_json(path)["archives"] if path.exists() else {}
    sources, records = {}, {}
    for name, key in FLAGS.items():
        selected = getattr(args, f"{key}_starts")
        if selected is None and name in previous:
            selected = Path(previous[name]["source"])
        records[name], sources[name] = resolve_starts(args.exp_root, name, selected)
        print(
            f"{name}: {len(records[name])} starts at {sources[name]['source']} K0={sources[name]['k0']:.4f}",
            flush=True,
        )

    rows = {t: {name: records[name][t] for name in REFERENCE} for t in sorted(records["DiffusionDrive"])}
    for t, starts in rows.items():
        if len({s["log"] for s in starts.values() if s["log"]}) > 1:
            raise ValueError(f"Different planner logs for token {t}")
    cache, score = make_scorer(args)
    missing = [t for t in rows if t not in cache.metric_cache_paths or not cache.metric_cache_paths[t].is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing metric files, e.g. {missing[:3]}")
    first = next(iter(rows))
    replay(first, rows[first], cache, score)
    inputs = {
        "archives": sources,
        "token_digest": NAVTEST_TOKEN_DIGEST,
        "count": TOTAL,
        "devkit": str(args.devkit_root),
        "scoring": scoring_identity(args.devkit_root),
        "metric_cache": str(args.metric_cache),
        "metadata": {p.name: sha256(p) for p in sorted((args.metric_cache / "metadata").glob("*.csv"))},
    }
    bind(path, inputs)
    print(f"Canonical navtest coverage and first paired K0 replay verified ({first})", flush=True)
    return rows, inputs


def checkpoint_info(path, cache_fingerprint):
    digest = sha256(path)
    run = read_json(path.parent / "run.json")
    done = read_json(path.parent / "TRAINING_COMPLETE.json")
    recipe = read_json(Path(__file__).resolve().parents[2] / "configs/navsim_flowr2a_b512_e100_R2m.json")
    if (
        path.name != "final_ema.pt"
        or done["final_ema_sha256"] != digest
        or done["epochs"] != 100
        or done["step"] != 16600
        or run["signature"] != done["signature"]
        or fingerprint(run["protocol"]) != run["signature"]
        or run["protocol"]["cache_fingerprint"] != cache_fingerprint
        or run["global_batch"] != 512
        or run["planned_optimizer_updates"] != 16600
        or run["updates_per_epoch"] != 166
        or any(run["config"].get(k) != v for k, v in recipe.items() if k != "num_workers")
    ):
        raise ValueError("Expected completed B512/E100 final EMA with 16,600 R2m updates")
    return {"path": str(path), "sha256": digest, "signature": run["signature"]}


def validated_cache(cache_dir, tokens):
    from .cache import FlowDataset, verify_cache

    manifest = verify_cache(cache_dir)
    dataset = FlowDataset(cache_dir, "navtest")
    if dataset.manifest != manifest:
        raise ValueError("Cache changed during validation")
    if len(dataset.tokens) != len(tokens) or set(dataset.tokens) != set(tokens):
        raise ValueError("FlowR2A cached scene tokens differ from the archived navtest inputs")
    return dataset


def request_for(args, rows, inputs):
    dataset = validated_cache(args.cache_dir, rows)
    m = dataset.manifest
    pkg = Path(__file__).resolve().parent
    sources = (
        "evaluate.py",
        "model.py",
        "runtime.py",
        "cache.py",
        "../model/score_branch.py",
        "../navsim_dd/runtime.py",
        "../model/refinement.py",
        "../utils/normalizer.py",
    )
    return {
        "schema": "flowr2a-r2m-paired-navtest-v1",
        "input_digest": fingerprint(inputs),
        "checkpoint": checkpoint_info(args.checkpoint, m["cache_fingerprint"]),
        "gpus": args.gpus,
        "seed": 20260922,
        "ks": [0, 20],
        "code": {f: sha256(pkg / f) for f in sources},
        "runtime": execution_identity("cuda:0"),
        "cache": {k: m[k] for k in ("conditioner_identity", "navtest_fingerprint", "cache_fingerprint")},
    }


def paired_record(token, starts, cache, score, refiner, features):
    metric, digest, results = replay(token, starts, cache, score)
    scene, ego = features["scene"].numpy(), features["ego"].numpy()
    for name, start in starts.items():
        raw = start["poses"]
        refined = refiner.refine(raw.copy(), scene, ego, k=20)
        if refined.shape != (8, 3) or not np.isfinite(refined).all():
            raise ValueError(f"{name}/{token}: invalid K20 trajectory")
        results[name].update(k20=score(metric, refined), poses0=raw.tolist(), poses20=refined.tolist())
    return {"token": token, "metric_cache_sha256": digest, "planners": results}


def validate_record(row, token, starts):
    if row["token"] != token or row["planners"].keys() != REFERENCE.keys():
        raise ValueError(f"Unexpected token or planner in paired results for {token}")
    for name, pair in row["planners"].items():
        if pair["poses0"] != starts[name]["poses"].tolist():
            raise ValueError(f"{token}/{name}: archived poses changed")
        for k in ("k0", "k20"):
            if pair[k].keys() != METRICS or not all(0 <= x <= 1 for x in pair[k].values()):
                raise ValueError(f"{token}/{name}: invalid paired metrics")
        values = np.asarray(pair["poses20"])
        if values.shape != (8, 3) or not np.isfinite(values).all():
            raise ValueError(f"{token}/{name}: invalid paired K20")
        if not math.isclose(pair["k0"]["score"], starts[name]["metrics"]["score"], abs_tol=1e-9, rel_tol=0):
            raise ValueError(f"{token}/{name}: K0 changed")


def read_shard(path, rows, resume=False, cache=None):
    """Append-only prefix. A killed worker may leave one unfinished line."""
    tokens = list(rows)
    if path.exists():
        with path.open("rb+" if resume else "rb") as stream:
            for i, line in enumerate(stream):
                if not line.endswith(b"\n") and resume:
                    stream.truncate(stream.tell() - len(line))
                    break
                if i >= len(tokens) or not line.endswith(b"\n"):
                    raise ValueError(f"Extra or truncated row in {path}")
                token = tokens[i]
                row = json.loads(line)
                if row.pop("sha256") != fingerprint(row):
                    raise ValueError(f"{token}: changed results in {path}")
                validate_record(row, token, rows[token])
                if cache is not None and row["metric_cache_sha256"] != sha256(cache.metric_cache_paths[token]):
                    raise ValueError(f"{token}: cached metric changed since previous evaluation")
                yield row


def run_shard(rank, args, request, subset):
    import torch

    from .runtime import FlowR2ARefiner

    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    torch.manual_seed(request["seed"])
    cache, score = make_scorer(args)
    if (
        execution_identity(device) != request["runtime"]
        or sha256(args.checkpoint) != request["checkpoint"]["sha256"]
    ):
        raise ValueError("Worker execution environment or checkpoint changed")
    refiner = FlowR2ARefiner.from_checkpoint(args.checkpoint, device)
    if (
        refiner.training_signature != request["checkpoint"]["signature"]
        or refiner.weight_kind != "ema"
        or refiner.epoch != 100
        or (refiner.gamma, refiner.sigma) != (0.1, 0.1)
    ):
        raise ValueError("Unexpected K20 refiner checkpoint signature, epoch, sigma or gamma")
    refiner.require_conditioner(request["cache"]["conditioner_identity"])
    from .cache import FlowDataset

    data = FlowDataset(args.cache_dir, "navtest")
    if any(data.manifest[key] != value for key, value in request["cache"].items()):
        raise ValueError("Worker received a different frozen cache")
    index = {token: i for i, token in enumerate(data.tokens)}
    path = args.output / f"paired-{rank:04d}.jsonl"
    with lock(path.with_suffix(".lock")):
        start = sum(1 for _ in read_shard(path, subset, resume=True, cache=cache))
        print(f"shard {rank}: {start}/{len(subset)} paired scenes verified", flush=True)
        with path.open("a", encoding="utf-8") as stream:
            for i, (token, starts) in enumerate(subset.items(), 1):
                if i <= start:
                    continue
                result = paired_record(token, starts, cache, score, refiner, data[index[token]])
                result["sha256"] = fingerprint(result)
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                stream.flush()
                if i % 100 == 0 or i == len(subset):
                    print(f"shard {rank}: {i}/{len(subset)} paired scenes", flush=True)


def summarize(output, rows, workers):
    tokens = list(rows)
    matches = {name: [] for name in REFERENCE}
    for i in range(workers):
        subset = {t: rows[t] for t in tokens[i::workers]}
        for row in read_shard(output / f"paired-{i:04d}.jsonl", subset):
            for name, pair in row["planners"].items():
                matches[name].append((pair["k0"]["score"], pair["k20"]["score"]))
    report = {}
    for name, pairs in matches.items():
        if len(pairs) != TOTAL:
            raise ValueError(f"{name}: incomplete paired evaluation {len(pairs)}/{TOTAL}")
        k0 = check_k0(name, [a for a, _ in pairs])
        k20 = 100 * math.fsum(b for _, b in pairs) / TOTAL
        prior = REFERENCE[name][1]
        report[name] = {
            "k0": k0,
            "k20": k20,
            "delta_vs_k0": k20 - k0,
            "chainflow_k20": prior,
            "delta_vs_chainflow_k20": k20 - prior,
            "improved": sum(b > a for a, b in pairs),
            "tied": sum(b == a for a, b in pairs),
            "worsened": sum(b < a for a, b in pairs),
        }
    return {"count": TOTAL, "score_scale": "0..100", "planners": report}


def status(output):
    summary = output / "summary.json"
    if summary.exists():
        print(json.dumps(read_json(summary), indent=2))
    else:
        done = 0
        for path in output.glob("paired-*.jsonl"):
            with path.open("rb") as stream:
                done += sum(line.endswith(b"\n") for line in stream)
        print(f"DD + TrajDiff paired navtest: {done}/{TOTAL} written")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "exp-root",
        "devkit-root",
        "metric-cache",
        "dd-starts",
        "trajdiff-starts",
        "checkpoint",
        "cache-dir",
        "output",
    ):
        parser.add_argument("--" + key, type=lambda s: Path(s).expanduser().resolve(), required=key == "output")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.status:
        return status(args.output)
    required = ["exp_root", "metric_cache", "devkit_root"]
    if not args.check_only:
        required += ["checkpoint", "cache_dir"]
    for name in required:
        if not getattr(args, name):
            parser.error(f"Missing --{name.replace('_', '-')}")
    with lock(args.output / ".eval.lock"):
        rows, inputs = check_inputs(args)
        if args.check_only:
            return
        import torch

        if not 1 <= args.gpus <= torch.cuda.device_count():
            raise RuntimeError(f"Need {args.gpus} CUDA devices. Found {torch.cuda.device_count()}")
        request = request_for(args, rows, inputs)
        path = args.output / "request.json"
        if not path.exists() and any(args.output.glob("paired-*.jsonl")):
            raise ValueError("Found previous results without a request. Choose a new output.")
        bind(path, request)
        tokens = list(rows)
        with ProcessPoolExecutor(args.gpus, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [
                pool.submit(run_shard, i, args, request, {t: rows[t] for t in tokens[i :: args.gpus]})
                for i in range(args.gpus)
            ]
            for job in jobs:
                job.result()
        summary = summarize(args.output, rows, args.gpus)
        atomic_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
