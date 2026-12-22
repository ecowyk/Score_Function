"""Build once from OpenScene, with no ChainFlow, DD, reward or navtest target cache.

One resumable chunk per log. Pack into contiguous, memory-mapped arrays for
random sampling, so a shuffled epoch does not open ~85,000 files over NFS.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from score_function.navsim_chainflow.assets import lock
from score_function.navsim_chainflow.handoff import NAVTEST_TOKEN_DIGEST
from score_function.navsim_dd.runtime import make_normalizer
from score_function.utils.train_utils import (
    atomic_write,
    file_hash,
    fingerprint,
    read_json,
)

from . import native

SCHEMA = "flowr2a-navsim-v1"
COUNTS = {"train": 85109, "val": 18179, "navtest": 12146}
CONFIG = "navsim/planning/script/config"
FILTER = "common/train_test_split/scene_filter"
SPLIT_FILES = {
    f"{FILTER}/navtrain.yaml": "345bf212f793034fce0527628332ce576e94ff9a",
    f"{FILTER}/navtest.yaml": "be360b9134589799fb15f4444433cf6f424ded19",
    "training/default_train_val_test_log_split.yaml": "cf21915356f932c77bca6db3455c4ee7e84a6be0",
}
FIELDS = {"scene": ((64, 256), np.float16), "ego": ((256,), np.float16), "target": ((8, 4), np.float32)}


def _fields(split):
    return ("scene", "ego") if split == "navtest" else tuple(FIELDS)


def _tokens_hash(tokens):
    return hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest()


def split_plan(devkit):
    import yaml

    docs = []
    for name, sha in SPLIT_FILES.items():
        raw = (Path(devkit) / CONFIG / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != sha:
            raise ValueError(f"Unexpected FlowR2A split file: {name}")
        docs.append(yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)))
    train, test, assignment = docs
    for cfg in (train, test):
        if (
            cfg["num_history_frames"],
            cfg["num_future_frames"],
            cfg["frame_interval"],
            cfg["has_route"],
            cfg["max_scenes"],
        ) != (4, 10, 1, True, None):
            raise ValueError("Unexpected NAVSIM scene definition")
    desired = {key: set(d["tokens"]) for key, d in [("trainval", train), ("test", test)]}
    if (
        desired["trainval"] & desired["test"]
        or len(desired["trainval"]) != 103288
        or _tokens_hash(desired["test"]) != NAVTEST_TOKEN_DIGEST
    ):
        raise ValueError("Unexpected official NAVSIM token lists")
    jobs = [
        (s, log)
        for s in ("train", "val")
        for log in sorted(set(train["log_names"]) & set(assignment[s + "_logs"]))
    ]
    jobs += [("navtest", log) for log in sorted(test["log_names"])]
    if len({log for _, log in jobs}) != len(jobs) or len(jobs) != len(train["log_names"]) + len(
        test["log_names"]
    ):
        raise ValueError("Repeated or unassigned scene logs")
    return jobs, desired


def _part(split):
    return "test" if split == "navtest" else "trainval"


def _windows(frames, allowed):
    # Pinned SceneFilter, frame_interval=1. Preserve DD cache order within a log.
    windows = {}
    for i in range(3, len(frames) - 10):
        token = frames[i]["token"]
        if token in allowed and len(frames[i]["roadblock_ids"]) > 0:
            if token in windows:
                raise ValueError(f"Duplicate scene {token}")
            windows[token] = i
    return sorted(windows.items())


def _target(frames, current):
    # Equivalent to Scene.get_future_trajectory(8), without loading map annotations.
    from navsim.common.dataclasses import (
        Scene,
        StateSE2,
        convert_absolute_to_relative_se2_array,
    )

    poses = np.asarray(
        [Scene._build_ego_status(f).ego_pose for f in frames[current : current + 9]], dtype=np.float64
    )
    local = convert_absolute_to_relative_se2_array(StateSE2(*poses[0]), poses[1:]).astype(np.float32)
    return np.column_stack((local[:, :2], np.cos(local[:, 2]), np.sin(local[:, 2])))


def _features(frames, current, blobs, builder):
    from navsim.common.dataclasses import AgentInput

    # Never pass future frames (including ego state) to the conditioner.
    history = frames[current - 3 : current + 1]
    inp = AgentInput.from_scene_dict_list(history, blobs, 4, native.sensor_config())
    if any(x.lidar_pc is None or not x.lidar_pc.size for x in inp.lidars):
        raise ValueError(f"Missing LiDAR history for {frames[current]['token']}")
    return builder.compute_features(inp)


def _encode_log(args, model, executor, split, log, allowed, *, smoke=False):
    part = _part(split)
    blobs = args.data_root / "sensor_blobs" / part
    with (args.data_root / "navsim_logs" / part / f"{log}.pkl").open("rb") as stream:
        frames = pickle.load(stream)  # Trusted local NAVSIM scene logs.
    windows = _windows(frames, allowed)
    if not windows or any(frames[i]["log_name"] != log for _, i in windows):
        raise ValueError(f"No scenes or mismatched scene log: {log}")
    if smoke:
        windows = windows[:1]
    arrays = {k: np.empty((len(windows), *FIELDS[k][0]), dtype=FIELDS[k][1]) for k in _fields(split)}
    for start in range(0, len(windows), args.batch_size):
        chunk = windows[start : start + args.batch_size]
        indices = [i for _, i in chunk]
        examples = executor.map(lambda i: _features(frames, i, blobs, model.builder), indices)
        features = default_collate(list(examples))
        if smoke and args.native_check:
            print("Official forward comparison", native.check_native(model, features), flush=True)
        scene, ego = native.encode_batch(model, features)
        for k, value in (("scene", scene), ("ego", ego)):
            arrays[k][start : start + len(chunk)] = value.half().cpu().numpy()
        if "target" in arrays:
            arrays["target"][start : start + len(chunk)] = [_target(frames, i) for i in indices]
    if not all(np.isfinite(arr).all() for arr in arrays.values()):
        raise ValueError(f"Nonfinite value after cache conversion: {log}")
    return dict(tokens=np.asarray([t for t, _ in windows]), **arrays)


def _worker(rank, args, identity, jobs, desired):
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    model = native.load_encoder(args.devkit_root, args.checkpoint, device)
    assigned = jobs[rank :: args.gpus]
    count = 0
    with ThreadPoolExecutor(args.io_threads) as executor:
        for index, (split, log) in enumerate(assigned, 1):
            path = args.cache_dir / "parts" / split / (log + ".npz")
            marker = path.with_suffix(".json")
            if marker.exists():
                rec = read_json(marker)
                if rec["identity"] != identity or file_hash(path) != rec["sha256"]:
                    raise ValueError(f"Changed cache part: {path}")
            else:
                try:
                    data = _encode_log(args, model, executor, split, log, desired[_part(split)])
                except Exception as exc:
                    raise RuntimeError(f"Cannot encode {split}/{log}: {exc}") from exc
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as temp:
                    tmp = Path(temp) / path.name
                    np.savez(tmp, **data)
                    tmp.replace(path)
                rec = {"identity": identity, "count": len(data["tokens"]), "sha256": file_hash(path)}
                atomic_write(marker, rec)
            count += rec["count"]
            if index == 1 or index % 10 == 0 or index == len(assigned):
                atomic_write(
                    args.cache_dir / f"rank-{rank}.json",
                    {"logs": index, "total_logs": len(assigned), "scenes": count},
                )
                print(f"cache GPU {rank}: {index}/{len(assigned)} logs, {count} scenes", flush=True)


def _pack_split(root, split, logs, identity, count):
    folder = root / split
    folder.mkdir(exist_ok=True)
    names = _fields(split)
    tokens = []
    # No manifest until all three packs have been atomically published.
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        arrays = {
            k: np.lib.format.open_memmap(
                stage / f"{k}.npy", mode="w+", dtype=FIELDS[k][1], shape=(count, *FIELDS[k][0])
            )
            for k in names
        }
        for log in logs:
            path = root / "parts" / split / (log + ".npz")
            mark = read_json(path.with_suffix(".json"))
            if mark["identity"] != identity or file_hash(path) != mark["sha256"]:
                raise ValueError(f"Invalid feature chunk: {log}")
            with np.load(path, allow_pickle=False) as part:
                n = mark["count"]
                if (
                    set(part.files) != set(names) | {"tokens"}
                    or part["tokens"].shape != (n,)
                    or n <= 0
                    or len(tokens) + n > count
                ):
                    raise ValueError(f"Invalid fields or count: {log}")
                for k in names:
                    arr = part[k]
                    if arr.shape != (n, *FIELDS[k][0]) or arr.dtype != FIELDS[k][1] or not np.isfinite(arr).all():
                        raise ValueError(f"Invalid {k}: {log}")
                    arrays[k][len(tokens) : len(tokens) + n] = arr
                tokens.extend(part["tokens"].tolist())
        if len(tokens) != count or len(set(tokens)) != count:
            raise ValueError(
                f"Invalid {split} coverage: {len(tokens)} rows, {len(set(tokens))} unique, need {count}"
            )
        for arr in arrays.values():
            arr.flush()
        atomic_write(stage / "tokens.json", tokens)
        hashes = {}
        for f in stage.iterdir():
            hashes[f.name] = file_hash(f)
            f.replace(folder / f.name)
    return {"num_records": count, "hashes": hashes}, set(tokens)


def _normalizer(targets):
    xy = np.asarray(targets[:, :, :2], dtype=np.float64)
    return {"mean": [*xy.mean((0, 1)).tolist(), 0.0, 0.0], "std": [*xy.std((0, 1)).tolist(), 1.0, 1.0]}


def _publish(root, spec, jobs, desired):
    splits, seen = {}, {"trainval": set(), "test": set()}
    for split, count in COUNTS.items():
        logs = [log for subset, log in jobs if split == subset]
        splits[split], tokens = _pack_split(root, split, logs, fingerprint(spec), count)
        seen[_part(split)].update(tokens)
    if seen != desired:
        raise ValueError("Cache does not match the official NAVSIM token universe")
    normalizer = _normalizer(np.load(root / "train/target.npy", mmap_mode="r"))
    if not np.allclose(normalizer["std"][:2], [8.64588522, 2.18570890], atol=1e-5, rtol=0):
        raise ValueError(f"Unexpected train-only normalization versus R2m: {normalizer}")
    info = {"schema": SCHEMA, "conditioner_identity": spec["encoder"], "normalizer": normalizer, "splits": splits}
    info["cache_fingerprint"] = fingerprint([spec, normalizer, splits["train"], splits["val"]])
    info["navtest_fingerprint"] = fingerprint([spec["encoder"], splits["navtest"]])
    atomic_write(root / "manifest.json", info)
    return info


def verify_cache(root, spec=None):
    root = Path(root)
    info = read_json(root / "manifest.json")
    build = read_json(root / "build.json")
    if (
        (spec is not None and spec != build)
        or info["schema"] != SCHEMA
        or info["conditioner_identity"] != build["encoder"]
    ):
        raise ValueError("FlowR2A cache configuration or encoder mismatch")
    splits = info["splits"]
    if info["cache_fingerprint"] != fingerprint(
        [build, info["normalizer"], splits["train"], splits["val"]]
    ) or info["navtest_fingerprint"] != fingerprint([build["encoder"], splits["navtest"]]):
        raise ValueError("Cache manifest changed")
    for split, count in COUNTS.items():
        entry = splits[split]
        expected = {"tokens.json"} | {f"{k}.npy" for k in _fields(split)}
        if entry["num_records"] != count or set(entry["hashes"]) != expected:
            raise ValueError(f"Invalid cache manifest for {split}")
        for name, digest in entry["hashes"].items():
            if file_hash(root / split / name) != digest:
                raise ValueError(f"File changed in cache: {split}/{name}")
    return info


class FlowDataset(Dataset):
    """Map only the requested split. DataLoader spawn workers reopen their own mappings."""

    def __init__(self, cache_dir, split):
        self.root = Path(cache_dir) / split
        self.split = split
        self.manifest = read_json(Path(cache_dir) / "manifest.json")
        if self.manifest["schema"] != SCHEMA:
            raise ValueError("Wrong frozen feature cache")
        self.tokens = read_json(self.root / "tokens.json")
        if len(self.tokens) != self.manifest["splits"][split]["num_records"] or len(set(self.tokens)) != len(
            self.tokens
        ):
            raise ValueError("Invalid token list")
        self.norm = make_normalizer(self.manifest["normalizer"])
        self.arrays = None

    def __getstate__(self):
        return dict(self.__dict__, arrays=None)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, i):
        if self.arrays is None:
            self.arrays = {
                k: np.load(self.root / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in _fields(self.split)
            }
        row = {k: torch.from_numpy(arr[i].astype(np.float32, copy=True)) for k, arr in self.arrays.items()}
        if "target" in row:
            row["target"] = (row["target"] - self.norm.mean) / self.norm.std
        row["token"] = self.tokens[i]
        return row


def _spec(args):
    from importlib.metadata import version

    from .assets import CHECKPOINT_SHA256

    digest = file_hash(args.checkpoint)
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Expected official FlowR2A Stage 2 weights, got SHA256 {digest}")
    return {
        "schema": SCHEMA,
        "root": str(args.data_root),
        "batch_size": args.batch_size,
        "encoder": {
            "condition": native.CONDITION,
            "commit": native.FLOWR2A_COMMIT,
            "checkpoint_sha256": digest,
            "adapter": file_hash(native.__file__),
            "software": {k: version(k) for k in ("torch", "torchvision", "timm", "numpy")},
            "storage": "fp16",
        },
        "cache_code": file_hash(__file__),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "devkit-root", "checkpoint", "cache-dir"):
        parser.add_argument("--" + name, type=lambda s: Path(s).expanduser().resolve(), required=True)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--io-threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--native-check", action="store_true", help="Also compare to the upstream forward")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.io_threads, args.gpus) < 1 or args.gpus > torch.cuda.device_count():
        parser.error(f"Check batch size, threads and GPU count. Found {torch.cuda.device_count()} CUDA devices.")
    os.environ["OPENSCENE_DATA_ROOT"] = str(args.data_root)
    root = args.cache_dir
    native.activate_devkit(args.devkit_root)
    spec = _spec(args)
    jobs, desired = split_plan(args.devkit_root)
    for split, log in jobs:
        path = args.data_root / "navsim_logs" / _part(split) / f"{log}.pkl"
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.smoke or args.native_check:
        import cv2

        cv2.setNumThreads(1)
        model = native.load_encoder(args.devkit_root, args.checkpoint, "cuda:0")
        with ThreadPoolExecutor(1) as executor:
            for split in COUNTS:
                log = next(name for key, name in jobs if key == split)
                sample = _encode_log(args, model, executor, split, log, desired[_part(split)], smoke=True)
                print(
                    f"Verified {split}: {sample['tokens'][0]} C={sample['scene'].shape} g={sample['ego'].shape}",
                    flush=True,
                )
        if args.smoke:
            return
        del model
        torch.cuda.empty_cache()
    with lock(root / ".cache.lock"):
        build = root / "build.json"
        if build.exists() and read_json(build) != spec:
            raise ValueError("Cache already belongs to another set of inputs, code or batch size")
        if (root / "manifest.json").exists():
            verify_cache(root, spec)
            print(f"Verified existing cache at {root}", flush=True)
            return
        atomic_write(build, spec)
        torch.multiprocessing.spawn(_worker, args=(args, fingerprint(spec), jobs, desired), nprocs=args.gpus)
        result = _publish(root, spec, jobs, desired)
        print(f"Published cache {result['cache_fingerprint']} | {COUNTS} | {result['normalizer']}", flush=True)


if __name__ == "__main__":
    main()
