# Adapted for Plan-R1 pre-training inference only. See NOTICE.md and LICENSE.
import torch
import torch.nn as nn
from torch_geometric.data import Batch
from r1_native.layers import TwoLayerMLP
from r1_native.modules import Backbone, MapEncoder
from r1_native.utils import sample_with_top_k_top_p, move_dict_to_device, transform_point_to_global_coordinate, wrap_angle


class PlanR1(nn.Module):
    # Official config/val/pred.yaml. Only the three pred_* modules are used.
    def __init__(self, token_dict_path, num_tokens=1024, interval=5, hidden_dim=128,
                 num_historical_steps=20, num_future_steps=80, agent_radius=60,
                 polygon_radius=30, num_attn_layers=6, num_hops=4, num_heads=8, dropout=0.1):
        super().__init__()
        self.token_dict = torch.load(token_dict_path, map_location="cpu")
        self.num_future_intervals = num_future_steps // interval
        self.num_historical_intervals = num_historical_steps // interval
        self.pred_top_k = 1
        # pred model
        self.pred_backbone = Backbone(
            token_dict=self.token_dict,
            num_tokens=num_tokens,
            interval=interval,
            hidden_dim=hidden_dim,
            num_historical_steps=num_historical_steps,
            num_future_steps=num_future_steps,
            agent_radius=agent_radius,
            polygon_radius=polygon_radius,
            num_attn_layers=num_attn_layers,
            num_heads=num_heads,
            dropout=dropout
        )
        self.pred_map_encoder = MapEncoder(
            hidden_dim=hidden_dim,
            num_hops=num_hops,
            num_heads=num_heads,
            dropout=dropout
        )
        self.pred_decoder_head = TwoLayerMLP(input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=num_tokens)

    def pred_inference(self, data: Batch):
        map_encoder = self.pred_map_encoder
        backbone = self.pred_backbone
        decoder_head = self.pred_decoder_head

        polygon_embs = map_encoder(data=data)
        agent_embs, k_embs_dict = backbone.pre_inference(data=data)

        for _ in range(self.num_future_intervals):
            k_embs_dict, k_embs_step = backbone.inference(data=data, g_embs=polygon_embs, a_embs=agent_embs, k_embs_dict=k_embs_dict)
            logits_step = decoder_head(k_embs_step)
            action_step = sample_with_top_k_top_p(logits_step.unsqueeze(1), top_k=self.pred_top_k).squeeze(1).squeeze(1)

            data = self.transition(data, action_step)

        position = data['agent']['infer_position'][:, self.num_historical_intervals:]
        heading = data['agent']['infer_heading'][:, self.num_historical_intervals:]
        valid_mask = data['agent']['infer_valid_mask'][:, self.num_historical_intervals:]

        return data, position, heading, valid_mask

    def transition(self, data, action):
        next_data = data.clone()

        next_data['agent']['infer_token'] = torch.cat([next_data['agent']['infer_token'], action.unsqueeze(1)], dim=1)
        next_data['agent']['infer_token_mask'] = torch.cat([next_data['agent']['infer_token_mask'], next_data['agent']['infer_token_mask'][:, -1:]], dim=1)

        a_type = data['agent']['type']
        vehicle_mask = a_type == 0
        pedestrian_mask = a_type == 1
        bicycle_mask = a_type == 2

        token = torch.zeros(action.size(0), 3, device=action.device)
        self.token_dict = move_dict_to_device(self.token_dict, action.device)
        token[vehicle_mask] = self.token_dict['Vehicle'][action[vehicle_mask]]
        token[pedestrian_mask] = self.token_dict['Pedestrian'][action[pedestrian_mask]]
        token[bicycle_mask] = self.token_dict['Bicycle'][action[bicycle_mask]]
        token_position = transform_point_to_global_coordinate(token[:, :2], next_data['agent']['infer_position'][:, -1], next_data['agent']['infer_heading'][:, -1])
        token_heading = wrap_angle(token[:, 2] + next_data['agent']['infer_heading'][:, -1])

        next_data['agent']['infer_position'] = torch.cat([next_data['agent']['infer_position'], token_position.unsqueeze(1)], dim=1)
        next_data['agent']['infer_heading'] = torch.cat([next_data['agent']['infer_heading'], token_heading.unsqueeze(1)], dim=1)
        next_data['agent']['infer_valid_mask'] = torch.cat([next_data['agent']['infer_valid_mask'], next_data['agent']['infer_valid_mask'][:, -1:]], dim=1)

        return next_data
