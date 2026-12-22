"""Frozen C/g from the released FlowR2A TransFuser, before the query decoder.

Only cache workers need the upstream NAVSIM package. No reward cache, vocabulary,
flow generator, scoring heads, or additional ImageNet download is required.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from .assets import FLOWR2A_COMMIT

CONDITION = "flowr2a-s2-keyval64-status44-v1"
CAMERAS = ("cam_l0", "cam_f0", "cam_r0")
_INPUTS = {"camera_feature": (3, 256, 1024), "lidar_feature": (8, 256, 256), "status_feature": (44,)}
_ENCODER = ("_backbone.", "_bev_downscale.", "_status_encoding.", "_keyval_embedding.")

# Git blob IDs for the input path. Match both clean clones and unpacked archives.
_SOURCE_BLOBS = {
    "agents/flowr2a/flowr2a_backbone.py": "6ffcc16c87b2401411ba3f9479bc3cc9474f516f",
    "agents/flowr2a/flowr2a_config.py": "67f2d9c6efa21916a0b25f3c343711c6292d7ee2",
    "agents/flowr2a/flowr2a_features.py": "c398290c7e54e10422aff175f2a4c11ecfab87bb",
    "agents/flowr2a/flowr2a_model.py": "167e05b68854bec542b87023ccae84926794a17d",
    "common/dataclasses.py": "9233d2fca85baf262c705790644e772b9708b76d",
    "common/dataloader.py": "66332b6365f95899a5ec1d5cf741c21bf25f0769",
    "common/enums.py": "4e96bd6038db029763fee82cd7e62636c37fda71",
    "planning/simulation/planner/pdm_planner/utils/pdm_geometry_utils.py": "ecae2ee5224c980a4c05554831522c6d2ea1e262",
}


def activate_devkit(root):
    root = Path(root).expanduser().resolve()
    for name, expected in _SOURCE_BLOBS.items():
        data = (root / "navsim" / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
            raise ValueError(f"Expected hku-sail/FlowR2A {FLOWR2A_COMMIT} source for {name}")
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))
    import navsim

    if Path(navsim.__file__).resolve().parent != root / "navsim":
        raise RuntimeError(f"Another NAVSIM already loaded from {navsim.__file__}. Run in a fresh process.")
    return root


def sensor_config():
    from navsim.common.dataclasses import SensorConfig

    return replace(SensorConfig.build_no_sensors(), **{key: [3] for key in CAMERAS}, lidar_pc=[0, 1, 2, 3])


class _FrozenEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        from navsim.agents.flowr2a import flowr2a_backbone
        from navsim.agents.flowr2a.flowr2a_features import TransfuserFeatureBuilder

        self.builder = TransfuserFeatureBuilder(config)
        create_model = flowr2a_backbone.timm.create_model

        def offline(*args, **kwargs):
            # All image weights and buffers will be loaded strictly from the S2 ckpt.
            kwargs["pretrained"] = False
            kwargs.pop("pretrained_cfg_overlay", None)
            return create_model(*args, **kwargs)

        # Only temporarily replace FlowR2A's local reference. Leave timm itself untouched.
        with patch.object(flowr2a_backbone, "timm", SimpleNamespace(create_model=offline)):
            self._backbone = flowr2a_backbone.TransfuserBackbone(config)
        dim = config.tf_d_model
        self._bev_downscale = nn.Conv2d(self._backbone.num_features, dim, 1)
        self._status_encoding = nn.Linear(config.status_len, dim)
        self._keyval_embedding = nn.Embedding(config.lidar_vert_anchors * config.lidar_horz_anchors + 1, dim)

    def forward(self, camera_feature, lidar_feature, status_feature):
        _, bev, _ = self._backbone(camera_feature, lidar_feature)
        scene = self._bev_downscale(bev).flatten(2).transpose(1, 2)
        # The final positional vector applies only to the decoder memory. g is
        # the separate, unpositioned ego projection (four 11-D histories).
        return scene + self._keyval_embedding.weight[None, :-1], self._status_encoding(status_feature)


def _encoder_state(saved):
    if not isinstance(saved, dict) or not isinstance(saved.get("state_dict"), dict):
        raise TypeError("Expected flowr2a_s2.ckpt containing a Lightning state_dict")
    state = {}
    for key, value in saved["state_dict"].items():
        key = key.removeprefix("agent.").removeprefix("_transfuser_model.")
        if key.startswith(_ENCODER):
            if key in state or not torch.is_tensor(value):
                raise ValueError(f"Invalid or duplicate encoder parameter {key}")
            state[key] = value
    return state


def load_encoder(root, checkpoint, device):
    activate_devkit(root)
    from navsim.agents.flowr2a.flowr2a_config import TransfuserConfig

    config = TransfuserConfig(bkb_path="")
    model = _FrozenEncoder(config)
    state = _encoder_state(torch.load(Path(checkpoint).expanduser(), map_location="cpu", weights_only=True))
    missing = set(model.state_dict()).difference(state)
    if missing:
        raise ValueError(
            f"Incomplete FlowR2A checkpoint, missing {len(missing)} entries including {min(missing)}"
        )
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


def _inputs(features, device):
    batch = len(features["status_feature"])
    result = {}
    for name, shape in _INPUTS.items():
        value = features[name]
        if not torch.is_tensor(value) or value.shape != (batch, *shape) or not batch:
            raise ValueError(f"Expected collated FlowR2A {name} shape [{batch}, {shape}]")
        result[name] = value.to(device=device, dtype=torch.float32, non_blocking=True)
    return result


@torch.no_grad()
def encode_batch(model, features):
    """Extract fp32 [B,64,256] and [B,256] from collated TransfuserFeatureBuilder outputs."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("FlowR2A extraction needs a frozen eval-mode encoder")
    device = model._status_encoding.weight.device
    inputs = _inputs(features, device)
    with torch.autocast(device_type=device.type, enabled=False):
        scene, ego = model(**inputs)
    batch = len(inputs["status_feature"])
    if scene.shape != (batch, 64, 256) or ego.shape != (batch, 256):
        raise ValueError(f"Unexpected FlowR2A output shapes {scene.shape}, {ego.shape}")
    if not (torch.isfinite(scene).all() & torch.isfinite(ego).all()).item():
        raise ValueError("Nonfinite FlowR2A condition")
    return scene, ego


@torch.no_grad()
def check_native(model, features):
    """Optional smoke check using the original forward (requires the native planner imports).

    Intercept the decoder boundary. Share the frozen submodules, use a dummy query
    (independent of keyval), and never construct or run any trajectory heads.
    """
    from navsim.agents.flowr2a.flowr2a_model import V2TransfuserModel

    class BoundaryReached(Exception):
        pass

    scene, ego = encode_batch(model, features)
    inputs = _inputs(features, ego.device)
    captured = {}

    def capture_memory(query, keyval):
        captured["scene"] = keyval[:, :-1]
        raise BoundaryReached

    def capture_status(module, args, output):
        captured["ego"] = output

    proxy = SimpleNamespace(
        _backbone=model._backbone,
        _bev_downscale=model._bev_downscale,
        _keyval_embedding=model._keyval_embedding,
        _status_encoding=model._status_encoding,
        _query_embedding=SimpleNamespace(weight=ego.new_zeros(1, 256)),
        _tf_decoder=capture_memory,
    )
    hook = model._status_encoding.register_forward_hook(capture_status)
    try:
        with torch.autocast(device_type=ego.device.type, enabled=False):
            V2TransfuserModel.forward(proxy, inputs)
    except BoundaryReached:
        pass
    finally:
        hook.remove()
    report = {}
    for name, value in (("scene", scene), ("ego", ego)):
        torch.testing.assert_close(value, captured[name], atol=0, rtol=0)
        report[f"{name}_max_abs_error"] = (value - captured[name]).abs().max().item()
    return report
