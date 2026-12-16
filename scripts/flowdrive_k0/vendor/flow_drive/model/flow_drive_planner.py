"""FlowDrive 06f941e. Single trajectory only, no training or multi-candidate imports."""
import torch
import torch.nn as nn

from flow_drive.utils.normalizer import StateNormalizer, ObservationNormalizer
from flow_drive.utils.train_utils import get_noise_scheduler, load_checkpoint_directly
from flow_drive.utils.infer_utils import sample_action


class FlowDrivePlanner(nn.Module):
    def __init__(self, params, device, ckpt_path):
        super().__init__()
        self.encoder, self.decoder = load_checkpoint_directly(params, ckpt_path)
        self.encoder = self.encoder.to(device).eval()
        self.decoder = self.decoder.to(device).eval()
        self.params = params
        self.device = device
        self.noise_scheduler = get_noise_scheduler(params)
        self.action_normalizer = StateNormalizer.from_json(params.data_processing)
        self.observation_normalizer = ObservationNormalizer.from_json(
            params.data_processing
        )

    def forward(self, inputs: dict):
        with torch.inference_mode():
            inputs = self.observation_normalizer(inputs)

            encoder_outputs = self.encoder(inputs)

            action_norm, _ = sample_action(
                self.params,
                self.decoder,
                encoder_outputs,
                self.noise_scheduler,
                inputs["ego_current_state"][:, :4],  # [B, 4], x, y, cos, sin
            )  # [B, future_len, 3 or 4]

            action = self.action_normalizer.inverse(action_norm)

            # transform cos and sin to heading
            heading = torch.arctan2(action[:, :, 3], action[:, :, 2])
            action = torch.cat(
                [action[:, :, :2], heading.unsqueeze(-1)], dim=-1
            )  # [B, future_len, 3], x, y, yaw
        return action
