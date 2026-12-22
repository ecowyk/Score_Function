"""CPU tests for the FlowR2A checkpoint boundary. No NAVSIM import or network required."""

import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from score_function.navsim_flowr2a import native


@dataclass
class _Config:
    bkb_path: str = ""
    lidar_vert_anchors: int = 8
    lidar_horz_anchors: int = 8
    tf_d_model: int = 256
    status_len: int = 44


class _Reference:
    def forward(self, features):
        _, bev, _ = self._backbone(features["camera_feature"], features["lidar_feature"])
        bev = self._bev_downscale(bev).flatten(-2, -1).permute(0, 2, 1)
        ego = self._status_encoding(features["status_feature"])
        memory = torch.cat([bev, ego[:, None]], dim=1) + self._keyval_embedding.weight[None]
        self._tf_decoder(self._query_embedding.weight[None], memory)
        raise AssertionError("Decoder should never run")


@pytest.fixture()
def checkpoint(monkeypatch, tmp_path):
    def create_model(*, pretrained):
        assert not pretrained, "timm must not request a pretrained weight download"
        return nn.BatchNorm2d(1)

    class Backbone(nn.Module):
        num_features = 1

        def __init__(self, config):
            super().__init__()
            self.image_encoder = source.timm.create_model(pretrained=True)

        def forward(self, image, lidar):
            x = image[:, :1, :8, :8] + lidar[:, -1:, :8, :8]
            return None, self.image_encoder(x), None

    timm = SimpleNamespace(create_model=create_model)
    source = SimpleNamespace(TransfuserBackbone=Backbone, timm=timm)
    package = "navsim.agents.flowr2a"
    monkeypatch.setitem(sys.modules, package, SimpleNamespace(flowr2a_backbone=source))
    monkeypatch.setitem(sys.modules, package + ".flowr2a_config", SimpleNamespace(TransfuserConfig=_Config))
    builder = SimpleNamespace(TransfuserFeatureBuilder=lambda config: SimpleNamespace(config=config))
    monkeypatch.setitem(sys.modules, package + ".flowr2a_features", builder)
    monkeypatch.setitem(sys.modules, package + ".flowr2a_model", SimpleNamespace(V2TransfuserModel=_Reference))
    monkeypatch.setattr(native, "activate_devkit", lambda root: root)
    model = native._FrozenEncoder(_Config())
    assert source.timm is timm
    state = {"agent._transfuser_model." + name: value for name, value in model.state_dict().items()}
    state["agent._transfuser_model._trajectory_head.unused"] = torch.tensor(7.0)
    path = tmp_path / "flowr2a_s2.ckpt"
    torch.save({"state_dict": state}, path)
    return path, model


def features():
    return {
        "camera_feature": torch.randn(2, 3, 256, 1024),
        "lidar_feature": torch.randn(2, 8, 256, 256),
        "status_feature": torch.randn(2, 44),
    }


def test_encoder_matches_native_predecoder_memory(checkpoint):
    path, original = checkpoint
    model = native.load_encoder(path.parent, path, "cpu")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert not hasattr(model, "_trajectory_head")
    for key, value in model.state_dict().items():
        assert torch.equal(value, original.state_dict()[key])
    batch = features()
    report = native.check_native(model, batch)
    assert report == {"scene_max_abs_error": 0, "ego_max_abs_error": 0}
    assert not model._status_encoding._forward_hooks
    with torch.autocast("cpu", dtype=torch.bfloat16):
        c, g = native.encode_batch(model, batch)
    assert c.shape == (2, 64, 256) and g.shape == (2, 256)
    assert c.dtype == g.dtype == torch.float32
    assert torch.equal(g, model._status_encoding(batch["status_feature"]))
    with pytest.raises(RuntimeError, match="frozen"):
        native.encode_batch(model.train(), batch)


def test_reject_partial_duplicate_or_malformed_weights(checkpoint):
    path, _ = checkpoint
    saved = torch.load(path, weights_only=True)
    weights = saved["state_dict"]
    key = "agent._transfuser_model._keyval_embedding.weight"
    weights["_keyval_embedding.weight"] = weights[key]
    with pytest.raises(ValueError, match="duplicate"):
        native._encoder_state(saved)
    del weights["_keyval_embedding.weight"], weights[key]
    torch.save(saved, path)
    with pytest.raises(ValueError, match="Incomplete"):
        native.load_encoder(path.parent, path, "cpu")
    with pytest.raises(TypeError, match="state_dict"):
        native._encoder_state({"model": weights})


def test_require_full_history_and_finite_output(checkpoint):
    path, _ = checkpoint
    model = native.load_encoder(path.parent, path, "cpu")
    batch = features()
    with pytest.raises(ValueError, match="lidar_feature"):
        native.encode_batch(model, dict(batch, lidar_feature=batch["lidar_feature"][:, :2]))
    with pytest.raises(ValueError, match="status_feature"):
        native.encode_batch(model, dict(batch, status_feature=batch["status_feature"][:, -11:]))
    batch["status_feature"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        native.encode_batch(model, batch)


def test_sensor_config_requests_history_only_for_lidar(monkeypatch):
    @dataclass
    class Sensors:
        cam_f0: object = False
        cam_l0: object = False
        cam_r0: object = False
        cam_b0: object = False
        lidar_pc: object = False

        @classmethod
        def build_no_sensors(cls):
            return cls()

    monkeypatch.setitem(sys.modules, "navsim.common.dataclasses", SimpleNamespace(SensorConfig=Sensors))
    assert native.sensor_config() == Sensors([3], [3], [3], False, [0, 1, 2, 3])
