# nuPlan Reactive 失败分项诊断 & 近端平滑权重（Near-Horizon Ramp）推理实验指南

分支：`codex/reactive-failure-and-near-horizon-ramp-1205`  
日期：2026-12-05

本分支在不改动任何已训练权重、不干扰正在运行的 B4096 训练的前提下，提供两项面向服务器端 agent 的直接可执行任务：

1. **任务 1（零 GPU 耗时）**：对现有 `DP` 和 `Flow` 的 `hard_R` / `random_R`（以及 `dp_flow_R_gamma_20261125`）做逐场景配对分项诊断，精确锁定所有归零场景（`K0 > 0 -> K20 = 0`）到底触发了哪一个官方门控指标（碰撞 / 越界 / 逆行 / 未前进），并按场景类型分解贡献。
2. **任务 2（仅推理，不重训）**：在现有冻结 `S10-G`（epoch 529 final EMA）上测试**近端平滑权重 $w_t$**（`near_horizon_ramp_steps`，例如 `5` / `10` / `15` 步，对应前 0.5s / 1.0s / 1.5s 从 `0` 平滑过渡到 `1`），保持 $\sigma=0.1, \gamma=0.1, K=20$ 与中远端完整纠偏能力不变，保护近端执行帧不吃 2m 级平滑抖动。

---

## 0. 在服务器上拉取到独立 Worktree（不覆盖现有工作区）

```bash
git -C /home/data/wyk/Score_Function_TwoNode_1025 fetch origin codex/reactive-failure-and-near-horizon-ramp-1205
git -C /home/data/wyk/Score_Function_TwoNode_1025 worktree add --detach \
  /home/data/wyk/Score_Function_reactive_ramp_1205 FETCH_HEAD
cd /home/data/wyk/Score_Function_reactive_ramp_1205
```

先在服务器上用真实 PyTorch + pandas 环境跑一遍 CPU 单元测试（约 2 秒）：

```bash
CUDA_VISIBLE_DEVICES="" /home/data/wyk/envs/diffusion_planner/bin/python -m unittest discover \
  -s tests -p 'test_analyze_reactive_failures.py' -v
CUDA_VISIBLE_DEVICES="" /home/data/wyk/envs/diffusion_planner/bin/python -m unittest discover \
  -s tests -p 'test_near_horizon_ramp.py' -v
```

---

## 1. 任务一：排查 Reactive 失败 Case 的分项指标（纯 CPU，几秒完成）

### 1.1 自动发现已有 Reactive 运行目录与分数

```bash
PY=/home/data/wyk/envs/diffusion_planner/bin/python

# 扫描 11/25 的 gamma sweep 目录（含 DP/Flow hard_R & random_R）
"$PY" scripts/analyze_reactive_failures.py \
  --discover /home/data/wyk/dataset/nuplan/exp/dp_flow_R_gamma_20261125

# 如需同时查找其他已有 Reactive K0/K20 目录，也可扫描对应父目录：
# "$PY" scripts/analyze_reactive_failures.py \
#   --discover /home/data/wyk/dataset/nuplan/exp/exp/simulation/closed_loop_reactive_agents
```

### 1.2 运行配对分项诊断（把上一步输出的实际路径填入）

```bash
PY=/home/data/wyk/envs/diffusion_planner/bin/python
OUT=/home/data/wyk/dataset/nuplan/exp/reactive_failure_diag_20261205

"$PY" scripts/analyze_reactive_failures.py \
  --pair "DP_hard_R_g01::<DP_HARD_R_K0_DIR>::<DP_HARD_R_K20_G01_DIR>" \
  --pair "DP_hard_R_g0025::<DP_HARD_R_K0_DIR>::<DP_HARD_R_K20_G0025_DIR>" \
  --pair "Flow_hard_R_g01::<FLOW_HARD_R_K0_DIR>::<FLOW_HARD_R_K20_G01_DIR>" \
  --pair "Flow_hard_R_g0025::<FLOW_HARD_R_K0_DIR>::<FLOW_HARD_R_K20_G0025_DIR>" \
  --output-dir "$OUT"
```

产出文件：
- `$OUT/overview.md` & `$OUT/overview.json`：多组对比总览（含总分 Δ、正/负贡献拆分、新增 0 分数与门控原因汇总）。
- `$OUT/<LABEL>_report.md`：单组完整报告（全场景子指标均值对比、每个新增 0 分场景触发的门控指标、Top-20 退化 / Top-10 改善明细、按 `scenario_type` 分组的均值 Δ）。
- `$OUT/<LABEL>_paired.csv`：全量逐场景配对明细。

**汇报重点**：请把 `overview.md` 和每组的「第 2 节子指标均值」「第 3 节新增 0 分场景及门控统计」回传。

---

## 2. 任务二：推理侧近端平滑权重 $w_t$ 验证（不重训）

数学形式（`near_horizon_ramp_steps = R > 0`，`t = 0..79` 对应未来 `0.1s..8.0s`）：
- `linear`：$w_t = \min(1,\, t / R)$（`t=0` 即 `0.1s` 处权重为 `0`，到 `t=R` 达到 `1.0`）
- `cosine`：$w_t = \frac{1}{2}(1 - \cos(\pi \min(1,\, t / R)))$
- 当 `R = 0` 时完全退化为原版 `refine_ego`（逐位一致）。

推荐优先测试 **`R = 10`（linear，保护前 1.0s）**，如有明显正向趋势再对比 `R = 5` / `R = 15` 或 `cosine`，并补跑 1 组 `hard_NR` 确认 NR 收益不掉。

> 注意：若八卡正在跑 B4096 训练，请在空闲卡或训练结束后执行，通过 `--gpus` / `CUDA_VISIBLE_DEVICES` 指定可用 GPU。

### 2.1 Diffusion Planner（`hard_R`、`random_R`，以及 `hard_NR` 回归核对）

统一使用冻结 `S10-G`（epoch 529 final EMA），`K=20, γ=0.1, σ=0.1`，推理种子 `reference_seed=20260922`：

```bash
cd /home/data/wyk/Score_Function_reactive_ramp_1205

PY=/home/data/wyk/envs/diffusion_planner/bin/python
CFG=/home/data/wyk/dataset/nuplan/exp/score_G_transfer_1014_v1/models/S10-G/config.json
CKPT=/home/data/wyk/dataset/nuplan/exp/score_G_transfer_1014_v1/models/S10-G/final_ema.pt
GPUS=0,1,2,3,4,5,6,7

# 1) DP test14-hard Reactive (R=10, linear)
bash sim_score_planner.sh \
  --python "$PY" --root /home/data/wyk \
  --config "$CFG" --checkpoint "$CKPT" \
  --name S10G_DP_hardR --split test14-hard \
  --challenge closed_loop_reactive_agents \
  --steps 20 --gamma 0.1 \
  --near-horizon-ramp-steps 10 --near-horizon-ramp-mode linear \
  --reference-seed 20260922 \
  --gpus "$GPUS"

# 2) DP test14-random Reactive (R=10, linear)
bash sim_score_planner.sh \
  --python "$PY" --root /home/data/wyk \
  --config "$CFG" --checkpoint "$CKPT" \
  --name S10G_DP_randomR --split test14-random \
  --challenge closed_loop_reactive_agents \
  --steps 20 --gamma 0.1 \
  --near-horizon-ramp-steps 10 --near-horizon-ramp-mode linear \
  --reference-seed 20260922 \
  --gpus "$GPUS"

# 3) DP test14-hard Non-Reactive 回归核对（确认 NR 仍稳健）
bash sim_score_planner.sh \
  --python "$PY" --root /home/data/wyk \
  --config "$CFG" --checkpoint "$CKPT" \
  --name S10G_DP_hardNR --split test14-hard \
  --challenge closed_loop_nonreactive_agents \
  --steps 20 --gamma 0.1 \
  --near-horizon-ramp-steps 10 --near-horizon-ramp-mode linear \
  --reference-seed 20260922 \
  --gpus "$GPUS"
```

*(正式开跑前可加 `--dry-run` 检查生成命令与输出目录。)*

### 2.2 Flow Planner（CFG=1.8，`hard_R` 与 `random_R`）

`scripts/sim_flow_reactive_ramp.sh` 自动将**本 worktree 放在 `PYTHONPATH` 第一位**（避免被旧版 `FROZEN_SCORE_CODE` 遮蔽新参数），复现已有 `K0` 的精确场景集、Reactive `IDMAgents` 协议和随机种子，无需重跑 K0，并在跑完后自动输出相对 K0 的分项诊断报告：

```bash
cd /home/data/wyk/Score_Function_reactive_ramp_1205

# 1) Flow test14-hard Reactive (R=10, linear, CFG=1.8)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/sim_flow_reactive_ramp.sh \
  --reference-k0 <FLOW_HARD_R_K0_DIR> \
  --output /home/data/wyk/dataset/nuplan/exp/flow_hardR_ramp10_linear_1205 \
  --ramp-steps 10 --ramp-mode linear --cfg-weight 1.8 --workers 8

# 2) Flow test14-random Reactive (R=10, linear, CFG=1.8)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/sim_flow_reactive_ramp.sh \
  --reference-k0 <FLOW_RANDOM_R_K0_DIR> \
  --output /home/data/wyk/dataset/nuplan/exp/flow_randomR_ramp10_linear_1205 \
  --ramp-steps 10 --ramp-mode linear --cfg-weight 1.8 --workers 8
```

> 若想再对比 `R=5` 或 `R=15` 或 `cosine`，只需修改 `--near-horizon-ramp-steps` / `--ramp-steps`、`--ramp-mode` 以及新的 `--output` 目录。

### 2.3 跑完后自动与原 K0 / 原 K20(ramp=0) 配对对比

```bash
PY=/home/data/wyk/envs/diffusion_planner/bin/python
"$PY" scripts/analyze_reactive_failures.py \
  --pair "DP_hard_R_ramp10_vs_K0::<DP_HARD_R_K0_DIR>::<NEW_DP_RAMP10_DIR>" \
  --pair "DP_hard_R_ramp10_vs_oldK20::<DP_HARD_R_K20_G01_DIR>::<NEW_DP_RAMP10_DIR>" \
  --output-dir /home/data/wyk/dataset/nuplan/exp/reactive_ramp10_diag_20261205
```

---

## 3. 代码改动清单与验证边界

- `score_function/utils/temporal_weights.py`：纯 Python 近端时间步权重与参数校验。
- `score_function/model/refinement.py`：`refine_ego` 新增可选参数 `near_horizon_ramp_steps=0`、`near_horizon_ramp_mode="linear"`；默认 `0` 与原版逐位一致。
- `score_function/utils/config.py`、`score_function/model/refined_planner.py`、`score_function/planner/planner.py`、`configs/nuplan_planner.yaml`、`sim_score_planner.sh`：透传新参数并新增可选 `--reference-seed` 覆盖。
- `urban_driver_score/planner.py`、`flow_score/planner.py`：向后兼容透传新参数并写入 `refinement_audit`。
- `scripts/analyze_reactive_failures.py`：nuPlan 官方 aggregator parquet 配对诊断与 0 分门控归因脚本。
- `scripts/evaluate_flow_reactive_ramp.py`、`scripts/sim_flow_reactive_ramp.sh`：Flow Planner 近端平滑权重评测封装（复用已有 K0，自动做 smoke 检验、audit 校验与失败诊断）。
- `tests/test_analyze_reactive_failures.py`、`tests/test_near_horizon_ramp.py`：回归单元测试。
