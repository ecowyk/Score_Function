# K0 adaptation: keep only the original single-trajectory sampler.
import torch


def sample_action(params, noise_pred_net, obs_cond, sampler, ego_current_state):
    # ego_current_state: [B, 10] -> [B, 4], x, y, cos, sin
    sampler.set_timesteps(params.inference.flow_inference_iter)
    device = obs_cond["encoding"].device
    B = obs_cond["encoding"].shape[0]
    T = params.diffuser.pred_horizon
    A = 4

    x_t = torch.randn((B, T, A), device=device)  # [B, T, 4]
    x_t = torch.cat([ego_current_state.unsqueeze(1), x_t], dim=1)  # [B, T + 1, A]

    history = [x_t[:, 1:, :]]
    float_ts = sampler.timesteps
    int_ts = torch.linspace(
        0, sampler.config.num_train_timesteps - 1, steps=len(float_ts), device=device
    ).long()
    for t_int, t_float in zip(int_ts, float_ts):
        with torch.no_grad():
            model_out = noise_pred_net(x_t, t_int, global_cond=obs_cond)
            x_t_minus_1 = sampler.step(model_out, t_float, x_t).prev_sample
            x_t_minus_1[:, 0, :] = (
                ego_current_state  # Keep the first step as the current state
            )
        x_t = x_t_minus_1.detach()
        history.append(x_t[:, 1:, :].detach())
    return x_t[:, 1:, :], history
