# Projected MDI（凸半空间进度保持投影）在 B4096 上的验证指南

分支：`codex/projected-mdi-progress-1208`  
日期：2026-12-08

## 1. 数学机制与实现摘要

当初始 proposal 具有明确前进意图（有效纵向速度指标 $p(\tau_0) = \sum_{t=1}^{T} t\,x_{t,0} > 0$）时，在闭凸半空间
$$\mathcal{C}_\alpha(z_0) = \left\{z \in \mathbb{R}^{T\times 4} \;:\; \sum_{t=1}^{T} t\,x_t(z) \ge \alpha \sum_{t=1}^{T} t\,x_{t,0}\right\}, \quad \alpha \in [0, 1]$$
上执行精确欧氏正交投影（Projected MDI）：
$$z_{k+1} = \Pi_{\text{head}}\!\Big(\Pi_{\mathcal{C}_\alpha(z_0)}\big(z_k + \gamma\sigma^2 s_\phi(z_k, c)\big)\Big).$$

- 归一化坐标中仅修改 $x$ 通道并按 $t = 1\dots 80$ 线性补齐恒定速度增量（$t=0$ 处零跳变）；$y$、$\cos\theta$、$\sin\theta$ 逐位不变，与单位圆航向投影精确交换；
- 原 proposal 静止或倒车（$p(\tau_0) \le 0$）时约束自动不激活；$\alpha = 0$ 时逐位退化为原版 `refine_ego`；
- 闭凸集欧氏投影严格保持 Proposition 1 的单步密度上升界（无需全局 Lipschitz 假设）。
- `flow_score/planner.py` 与 `scripts/evaluate_flow_reactive_ramp.py` 已同步支持 **B4096（epoch 1058）** 与原 **S10-G（epoch 529）** 两套权重。

---

## 2. 在服务器上拉取到独立 Worktree 并跑单测

```bash
git -C /home/data/wyk/Score_Function_TwoNode_1025 fetch origin codex/projected-mdi-progress-1208
git -C /home/data/wyk/Score_Function_TwoNode_1025 worktree add --detach \
  /home/data/wyk/Score_Function_projected_mdi_1208 FETCH_HEAD
cd /home/data/wyk/Score_Function_projected_mdi_1208

CUDA_VISIBLE_DEVICES="" /home/data/wyk/envs/diffusion_planner/bin/python -m unittest discover \
  -s tests -p 'test_projected_mdi_progress.py' -v
CUDA_VISIBLE_DEVICES="" /home/data/wyk/envs/diffusion_planner/bin/python -m unittest discover \
  -s tests -p 'test_model_contracts.py' -v
```

---

## 3. 核心验证实验：B4096 + Projected MDI（优先测 $\alpha = 0.90$）

B4096 路径：
- `SCORE_CONFIG=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/config.json`
- `SCORE_CHECKPOINT=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/final_ema.pt`

### 3.1 优先验证 1：Flow Planner（CFG=1.8，`hard_R` 与 `random_R`，B4096 + $\alpha=0.90$）

```bash
cd /home/data/wyk/Score_Function_projected_mdi_1208

export SCORE_CONFIG=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/config.json
export SCORE_CHECKPOINT=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/final_ema.pt

# 1) Flow test14-hard Reactive (B4096, alpha=0.90)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/sim_flow_reactive_ramp.sh \
  --reference-k0 <FLOW_HARD_R_K0_DIR> \
  --output /home/data/wyk/dataset/nuplan/exp/b4096_flow_hardR_prog09_1208 \
  --min-progress-ratio 0.9 --cfg-weight 1.8 --workers 8

# 2) Flow test14-random Reactive (B4096, alpha=0.90)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/sim_flow_reactive_ramp.sh \
  --reference-k0 <FLOW_RANDOM_R_K0_DIR> \
  --output /home/data/wyk/dataset/nuplan/exp/b4096_flow_randomR_prog09_1208 \
  --min-progress-ratio 0.9 --cfg-weight 1.8 --workers 8
```

### 3.2 优先验证 2：Diffusion Planner（`hard_R`、`random_R` 及 `hard_NR` 回归核对，B4096 + $\alpha=0.90$）

```bash
cd /home/data/wyk/Score_Function_projected_mdi_1208

PY=/home/data/wyk/envs/diffusion_planner/bin/python
CFG=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/config.json
CKPT=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/final_ema.pt
GPUS=0,1,2,3,4,5,6,7

# 1) DP hard_R (B4096, alpha=0.90)
bash sim_score_planner.sh \
  --python "$PY" --root /home/data/wyk \
  --config "$CFG" --checkpoint "$CKPT" \
  --name B4096_DP_hardR --split test14-hard \
  --challenge closed_loop_reactive_agents \
  --steps 20 --gamma 0.1 --min-progress-ratio 0.9 \
  --reference-seed 20260922 --gpus "$GPUS"

# 2) DP random_R (B4096, alpha=0.90)
bash sim_score_planner.sh \
  --python "$PY" --root /home/data/wyk \
  --config "$CFG" --checkpoint "$CKPT" \
  --name B4096_DP_randomR --split test14-random \
  --challenge closed_loop_reactive_agents \
  --steps 20 --gamma 0.1 --min-progress-ratio 0.9 \
  --reference-seed 20260922 --gpus "$GPUS"

# 3) DP hard_NR (B4096, alpha=0.90) —— 核对 NR 碰撞与总分不掉
bash sim_score_planner.sh \
  --python "$PY" --root /home/data/wyk \
  --config "$CFG" --checkpoint "$CKPT" \
  --name B4096_DP_hardNR --split test14-hard \
  --challenge closed_loop_nonreactive_agents \
  --steps 20 --gamma 0.1 --min-progress-ratio 0.9 \
  --reference-seed 20260922 --gpus "$GPUS"
```

### 3.3 跑完后自动输出配对分项诊断

```bash
PY=/home/data/wyk/envs/diffusion_planner/bin/python
"$PY" scripts/analyze_reactive_failures.py \
  --pair "B4096_DP_hardR_p09::<DP_HARDR_K0>::<NEW_DP_HARDR>" \
  --pair "B4096_Flow_hardR_p09::<FLOW_HARDR_K0>::<NEW_FLOW_HARDR>" \
  --pair "B4096_DP_randomR_p09::<DP_RANDOMR_K0>::<NEW_DP_RANDOMR>" \
  --pair "B4096_Flow_randomR_p09::<FLOW_RANDOMR_K0>::<NEW_FLOW_RANDOMR>" \
  --output-dir /home/data/wyk/dataset/nuplan/exp/reactive_diag_b4096_prog09_20261208
```

*(如 $\alpha=0.90$ 已大幅翻正但仍有少量 `Prog` 归零，可顺手再补测 $\alpha=0.95$；如碰撞略降则测 $\alpha=0.80$。)*
