"""FlowDrive 06f941e, K0 subset with strict weights and local config instead of MLflow."""
import io
import json
import random
from pathlib import Path
from types import SimpleNamespace as ConfigBox

import numpy as np
import torch
import yaml

from flow_drive.euler import FlowMatchEulerDiscreteScheduler
from fd_checkpoint import verified_bytes


def load_params():
    folder = Path(__file__).resolve().parents[1] / "config"
    raw = yaml.safe_load((folder / "config.yaml").read_text())
    params = ConfigBox(**{k: ConfigBox(**v) for k, v in raw.items()})
    params.data_processing.normalization_file_path = str(folder / "normalization.json")
    if (params.data_processing.future_time_horizon, params.diffuser.pred_horizon,
            params.inference.flow_train_iter, params.inference.flow_inference_iter) != (4, 40, 2000, 8):
        raise ValueError("Expected official FlowDrive 4s / 40 poses / 2000 train / 8 inference")
    return params


def openjson(path):
    return json.loads(Path(path).read_text())


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_diffuser(params: ConfigBox):
    action_dim = 4
    pred_horizon = params.diffuser.pred_horizon + 1  # Append the current ego state
    from flow_drive.model.module.dit import DiT

    noise_pred_net = DiT(
        n_blocks=params.diffuser.n_blocks,
        action_dim=action_dim,
        pred_horizon=pred_horizon,
        hidden_dim=params.diffuser.hidden_dim,
        heads=params.diffuser.num_heads,
        dropout=params.diffuser.dropout,
    )
    return noise_pred_net


def get_encoder(params: ConfigBox):
    from flow_drive.model.module.encoder import Encoder

    encoder = Encoder(params.encoder)
    return encoder


def get_noise_scheduler(params: ConfigBox):
    return FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=params.inference.flow_train_iter
    )


def load_checkpoint_directly(params, path):
    """Copy all shadow parameters in the same order as EMAModel.copy_to."""
    ckpt = torch.load(io.BytesIO(verified_bytes(path)), map_location="cpu", weights_only=True)
    encoder, decoder = get_encoder(params), get_diffuser(params)
    decoder_key = "ema_decoder_state_dict" if "ema_decoder_state_dict" in ckpt else "ema_state_dict"
    with torch.no_grad():
        for key, model in (("ema_encoder_state_dict", encoder), (decoder_key, decoder)):
            src = ckpt[key]["shadow_params"]
            dst = list(model.parameters())
            if len(src) != len(dst) or not dst:
                raise ValueError(f"{key}: {len(src)} EMA tensors for {len(dst)} parameters")
            for i, (x, y) in enumerate(zip(src, dst)):
                if x.shape != y.shape or x.dtype != y.dtype or not torch.isfinite(x).all():
                    raise ValueError(f"{key}: invalid tensor {i}, expected {y.shape} {y.dtype}")
                y.copy_(x)
    return encoder, decoder
