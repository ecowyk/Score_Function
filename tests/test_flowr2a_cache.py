"""CPU coverage for OpenScene history isolation, feature packing and cache provenance."""

import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from score_function.navsim_flowr2a import cache


def test_history_target_and_navtest_boundary(tmp_path, monkeypatch):
    frames = [{"token": f"t{i}", "index": i, "log_name": "L", "roadblock_ids": ["lane"]} for i in range(16)]
    # Only frames 3..5 have the entire 4+10 window. Order differs from timestamp order.
    frames[3]["token"] = "z"
    frames[4]["roadblock_ids"] = []
    allowed = {f["token"] for f in frames}
    assert cache._windows(frames, allowed) == [("t5", 5), ("z", 3)]
    for part in ("trainval", "test"):
        path = tmp_path / "navsim_logs" / part / "L.pkl"
        path.parent.mkdir(parents=True)
        path.write_bytes(pickle.dumps(frames))

    def load_history(history, blobs, n, sensors):
        i = history[-1]["index"]
        assert [f["index"] for f in history] == list(range(i - 3, i + 1))
        assert n == 4 and sensors == "four-frames"
        assert blobs.parent == tmp_path / "sensor_blobs"
        return SimpleNamespace(
            lidars=[SimpleNamespace(lidar_pc=f.get("points", np.ones((6, 1)))) for f in history], index=i
        )

    def status(frame):
        t = frame["index"]
        return SimpleNamespace(ego_pose=[1e7 + t * 0.25, -2 * t, np.pi / 2 * t])

    fake = SimpleNamespace(
        AgentInput=SimpleNamespace(from_scene_dict_list=load_history),
        Scene=SimpleNamespace(_build_ego_status=status),
        StateSE2=lambda *pose: pose,
        convert_absolute_to_relative_se2_array=lambda origin, poses: poses - origin,
    )
    monkeypatch.setitem(sys.modules, "navsim.common.dataclasses", fake)
    monkeypatch.setattr(cache.native, "sensor_config", lambda: "four-frames")
    builder = SimpleNamespace(compute_features=lambda inp: {"i": inp.index})
    model = SimpleNamespace(builder=builder)

    def encode(_model, batch):
        values = batch["i"].float()[:, None]
        return values[:, :, None].expand(-1, 64, 256), -values.expand(-1, 256)

    monkeypatch.setattr(cache.native, "encode_batch", encode)
    args = SimpleNamespace(data_root=tmp_path, batch_size=2, native_check=False)
    with ThreadPoolExecutor(2) as pool:
        train = cache._encode_log(args, model, pool, "train", "L", allowed)
        monkeypatch.setattr(cache, "_target", lambda *_: pytest.fail("navtest requested a label"))
        test = cache._encode_log(args, model, pool, "navtest", "L", allowed)
    for part in (train, test):
        assert part["tokens"].tolist() == ["t5", "z"]
        assert part["scene"].dtype == part["ego"].dtype == np.float16
        np.testing.assert_array_equal(part["scene"][:, 0, 0], [5, 3])
        np.testing.assert_array_equal(part["ego"][:, 0], [-5, -3])
    assert "target" not in test and train["target"].dtype == np.float32
    t = np.arange(1, 9)
    expected = np.column_stack([t * 0.25, -2 * t, np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)])
    np.testing.assert_allclose(train["target"], np.stack([expected, expected]), atol=1e-6)
    frames[0]["points"] = None
    with pytest.raises(ValueError, match="Missing LiDAR"):
        cache._features(frames, 3, tmp_path / "sensor_blobs/trainval", builder)


@pytest.fixture()
def chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "COUNTS", {"train": 2, "val": 1, "navtest": 1})
    spec = {"encoder": {"condition": "test"}, "batch_size": 2}
    cache.atomic_write(tmp_path / "build.json", spec)
    jobs = [("train", "a"), ("train", "b"), ("val", "c"), ("navtest", "d")]
    for i, (split, name) in enumerate(jobs):
        path = tmp_path / "parts" / split / f"{name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "tokens": [name],
            "scene": np.full((1, 64, 256), i, dtype=np.float16),
            "ego": np.full((1, 256), -i, dtype=np.float16),
        }
        if split != "navtest":
            # Only the two train samples yield the required R2m standard deviations.
            sign = (-1, 1, 100)[i]
            arrays["target"] = np.tile([sign * 8.64588522, sign * 2.18570890, 1, 0], (1, 8, 1)).astype(np.float32)
        np.savez(path, **arrays)
        cache.atomic_write(
            path.with_suffix(".json"),
            {"identity": cache.fingerprint(spec), "count": 1, "sha256": cache.file_hash(path)},
        )
    return tmp_path, spec, jobs, {"trainval": {"a", "b", "c"}, "test": {"d"}}


def test_publish_and_mmap(chunks):
    root, spec, _, _ = chunks
    manifest = cache._publish(*chunks)
    assert cache.verify_cache(root, spec) == manifest
    train = cache.FlowDataset(root, "train")
    row = train[1]
    assert row["token"] == "b" and row["scene"].dtype == row["ego"].dtype == torch.float32
    assert (row["scene"] == 1).all() and (row["ego"] == -1).all()
    torch.testing.assert_close(row["target"], torch.tensor([1.0, 1.0, 1.0, 0.0]).expand(8, 4))
    reopened = pickle.loads(pickle.dumps(train))
    assert reopened.arrays is None and reopened[0]["token"] == "a"
    assert set(cache.FlowDataset(root, "navtest")[0]) == {"token", "scene", "ego"}
    assert not (root / "navtest/target.npy").exists()
    with pytest.raises(ValueError, match="configuration or encoder mismatch"):
        cache.verify_cache(root, dict(spec, batch_size=4))
    (root / "train/tokens.json").write_text('["b","a"]')
    with pytest.raises(ValueError, match="File changed"):
        cache.verify_cache(root)


def test_fail_closed_on_wrong_tokens_or_corrupt_part(chunks):
    root, spec, jobs, desired = chunks
    with pytest.raises(ValueError, match="token universe"):
        cache._publish(root, spec, jobs, dict(desired, test={"other"}))
    assert not (root / "manifest.json").exists()
    (root / "parts/train/a.npz").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Invalid feature chunk"):
        cache._publish(*chunks)
    assert not (root / "manifest.json").exists()
