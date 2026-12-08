# Standstill Speed-Gated MDI（低速静止邻域门控）在 B4096 上的验证指南

分支：`codex/speed-gate-mdi-1208`  
日期：2026-12-08

## 1. 机制与动机

在 320 维轨迹空间中，所有静止专家轨迹坍缩到零方差单点 $(0,0,1,0)_{1:T}$，固定 $\sigma$ 高斯平滑后在零速度附近形成退化的高密度尖峰。逐帧解剖证实 `B4096` 在 Flow（5 例）和 DP（2 例）上全部 7 例 `Prog` 归零均发生在 **0.0–1.22 m/s** 的低速起步/蠕行段，而正常行驶与安全避撞均在 **2.3 m/s** 以上。

本分支新增极简、纯基于输入 proposal $\tau_0$ 自身的静止邻域速度门控：
- 计算 $\tau_0$ 前 $H=10$ 步（未来 `1.0 s`）的平均规划路径速度：
  $$v_{\text{1s}}(\tau_0) = \frac{1}{1.0\text{s}}\sum_{t=1}^{10} \|p_t - p_{t-1}\|_2,\quad p_0=(0,0)$$
- 若 $v_{\text{1s}}(\tau_0) < v_{\min}$（默认先测 **`1.5 m/s`**）：直接跳过 score 更新，零改动透传原 planner 轨迹（同时省去 20 次前向）；
- 若 $v_{\text{1s}}(\tau_0) \ge v_{\min}$：执行 **100% 原始无约束 MDI**（不改步长、不加投影，完整保留 `B4096` 的安全避撞增益与 Proposition 1）。

---

## 2. 在服务器上拉取到独立 Worktree 并跑单测

```bash
git -C /home/data/wyk/Score_Function_TwoNode_1025 fetch origin codex/speed-gate-mdi-1208
git -C /home/data/wyk/Score_Function_TwoNode_1025 worktree add --detach \
  /home/data/wyk/Score_Function_speed_gate_1208 FETCH_HEAD
cd /home/data/wyk/Score_Function_speed_gate_1208

CUDA_VISIBLE_DEVICES="" /home/data/wyk/envs/diffusion_planner/bin/python -m unittest discover \
  -s tests -p 'test_speed_gate.py' -v
CUDA_VISIBLE_DEVICES="" /home/data/wyk/envs/diffusion_planner/bin/python -m unittest discover \
  -s tests -p 'test_model_contracts.py' -v
```

---

## 3. 核心验证实验：B4096 + `--min-speed-mps 1.5`（$H=10$ 即 1.0s）

B4096 路径：
- `SCORE_CONFIG=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/config.json`
- `SCORE_CHECKPOINT=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/final_ema.pt`

### 3.1 优先验证 1：Flow Planner（CFG=1.8，`hard_R` & `random_R`）

```bash
cd /home/data/wyk/Score_Function_speed_gate_1208

export SCORE_CONFIG=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/config.json
export SCORE_CHECKPOINT=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/final_ema.pt

# 1) Flow test14-hard Reactive (B4096, v_min=1.5 m/s)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/sim_flow_reactive_ramp.sh \
  --reference-k0 <FLOW_HARD_R_K0_DIR> \
  --output /home/data/wyk/dataset/nuplan/exp/b4096_flow_hardR_vmin15_1208 \
  --min-speed-mps 1.5 --speed-horizon-steps 10 --cfg-weight 1.8 --workers 8

# 2) Flow test14-random Reactive (B4096, v_min=1.5 m/s)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/sim_flow_reactive_ramp.sh \
  --reference-k0 <FLOW_RANDOM_R_K0_DIR> \
  --output /home/data/wyk/dataset/nuplan/exp/b4096_flow_randomR_vmin15_1208 \
  --min-speed-mps 1.5 --speed-horizon-steps 10 --cfg-weight 1.8 --workers 8
```

### 3.2 优先验证 2：Diffusion Planner（`hard_R`、`random_R`、`hard_NR`）

```bash
cd /home/data/wyk/Score_Function_speed_gate_1208

PY=/home/data/wyk/envs/diffusion_planner/bin/python
CFG=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/config.json
CKPT=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/final_ema.pt
GPUS=0,1,2,3,4,5,6,7

# 1) DP hard_R (B4096, v_min=1.5 m/s)
bash sim_score_planner.sh \
  --python "$PY" --root /home/data/wyk \
  --config "$CFG" --checkpoint "$CKPT" \
  --name B4096_DP_hardR --split test14-hard \
  --challenge closed_loop_reactive_agents \
  --steps 20 --gamma 0.1 --min-speed-mps 1.5 --speed-horizon-steps 10 \
  --reference-seed 20260922 --gpus "$GPUS"

# 2) DP random_R (B4096, v_min=1.5 m/s)
bash sim_score_planner.sh \
  --python "$PY" --root /home/data/wyk \
  --config "$CFG" --checkpoint "$CKPT" \
  --name B4096_DP_randomR --split test14-random \
  --challenge closed_loop_reactive_agents \
  --steps 20 --gamma 0.1 --min-speed-mps 1.5 --speed-horizon-steps 10 \
  --reference-seed 20260922 --gpus "$GPUS"

# 3) DP hard_NR (B4096, v_min=1.5 m/s) —— 核对 NR 增益完整保持
bash sim_score_planner.sh \
  --python "$PY" --root /home/data/wyk \
  --config "$CFG" --checkpoint "$CKPT" \
  --name B4096_DP_hardNR --split test14-hard \
  --challenge closed_loop_nonreactive_agents \
  --steps 20 --gamma 0.1 --min-speed-mps 1.5 --speed-horizon-steps 10 \
  --reference-seed 20260922 --gpus "$GPUS"
```

### 3.3 跑完后自动输出配对分项诊断

```bash
PY=/home/data/wyk/envs/diffusion_planner/bin/python
"$PY" scripts/analyze_reactive_failures.py \
  --pair "B4096_Flow_hardR_v15::<FLOW_HARDR_K0>::<NEW_FLOW_HARDR>" \
  --pair "B4096_Flow_randomR_v15::<FLOW_RANDOMR_K0>::<NEW_FLOW_RANDOMR>" \
  --pair "B4096_DP_hardR_v15::<DP_HARDR_K0>::<NEW_DP_HARDR>" \
  --pair "B4096_DP_randomR_v15::<DP_RANDOMR_K0>::<NEW_DP_RANDOMR>" \
  --pair "B4096_DP_hardNR_v15::<DP_HARDNR_K0>::<NEW_DP_HARDNR>" \
  --output-dir /home/data/wyk/dataset/nuplan/exp/reactive_diag_b4096_vmin15_20261208
```
