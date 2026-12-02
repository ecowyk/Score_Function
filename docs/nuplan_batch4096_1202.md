# nuPlan S10-G：batch 4096，固定 244,398 次更新

这是 **nuPlan S10-G score 分支**的新训练对照。用户已确认使用 **8 卡 × 每卡 512 × 梯度累积 1**，由接手 agent 在服务器执行。这里没有启动服务器训练，也没有改动 NAVSIM / ChainFlow R2m。

## 固定的实验协议

| 项目 | 原 S10-G | 新 S10-G-b4096 |
|---|---:|---:|
| 训练帧数 | 947,912 | 947,912，同一缓存与划分 |
| Global batch | 2048 | **4096** |
| GPU × microbatch × accumulation | 8 × 256 × 1 | **8 × 512 × 1** |
| 每 epoch optimizer updates | 462 | 231 |
| Epochs | 529 | 1058 |
| 总 optimizer updates | 244,398 | **244,398** |
| 总样本呈现次数 | 500,527,104 | 1,001,054,208 |
| 学习率 | 5e-4 | 5e-4 |
| Warmup | 每 462 updates 变化，5 个参考 epoch | **逐 update 完整沿用原曲线** |
| 验证周期 | 每 1 epoch / 462 updates | 每 2 epochs / 462 updates |
| σ / EMA decay | 0.1 / 0.999 | 0.1 / 0.999 |
| 评测权重 | epoch 529 的最终 EMA | epoch 1058 的最终 EMA |

保持实际源配置中的训练 seed、验证 seed、模型、AdamW、weight decay、梯度裁剪、EMA、DP 官方增广、冻结 DP 与归一化不变。从头训练，不载入旧 S10-G 权重/optimizer。`20260922` 是此前闭环评测 seed，不把它强行改成训练 seed。

这是固定更新次数、增大 batch 的实验，样本呈现与计算量增加约一倍，不是等算力对照。相同 seed 不意味着加倍 batch 后仍有完全相同的噪声或增广采样序列。

## 改动与来源

- `score_function/utils/training_budget.py` 新增可选 `training.lr_reference_updates_per_epoch`。默认配置行为不变。新实验设置 **462**，保留 `warmup_epochs=5`；LR 仍按 `step // 462` 计算，不随新的数据 epoch 长度 231 缩短。
- `scripts/prepare_nuplan_batch4096.py` 读取真实 S10-G 的 `config.json`、`model_info.json`、`status.json`、`provenance.json`。拒绝错误 run、变化的缓存或不同预算。
- 准备脚本恢复原训练源码的 SHA256 对应版本，**只替换 training_budget.py**，把代码与配置固定到新实验目录；不依赖以后可能改变的工作区。逐一比较全部 244,398 步的新旧 LR。
- CPU 预检检查实际训练帧数、缓存、冻结 DP identity、sampler 预算、score 网络前向/反向。它不验证八卡运行时和显存；首次八卡启动仍需查看日志。
- `scripts/run_nuplan_batch4096.py` 使用已有 `train.sh` 启动，持有锁防止同一实验重复启动。训练完成后核对完整预算，从 `last.pt["ema_branch"]` 自动导出 `final_ema.pt`。不能误用验证最优 `best.pt`。

## 服务器执行

在已有仓库中新建独立 worktree，不修改正在使用的其他实验代码。若目标 worktree 已存在，直接检查它的提交并进入，不要覆盖。

```bash
git -C /home/data/wyk/Score_Function_TwoNode_1025 fetch origin codex/nuplan-b4096-fixed-updates-1202
git -C /home/data/wyk/Score_Function_TwoNode_1025 worktree add --detach \
  /home/data/wyk/Score_Function_nuplan_b4096_1202 FETCH_HEAD
cd /home/data/wyk/Score_Function_nuplan_b4096_1202

/home/data/wyk/envs/diffusion_planner/bin/python -u \
  scripts/prepare_nuplan_batch4096.py \
  --source-run /home/data/wyk/outputs/score_aligned_1004/G_sigma_1012_8gpu_v1/runs/S10-G \
  --experiment /home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202
```

准备成功才会生成 `plan.json`。默认从旧队列的 `code/fixed` 找原源码；若旧目录迁移，用 `--source-code /实际原源码目录` 补充查找位置。缺少原源码时应恢复原文件，不跳过来源校验。预检失败时看新目录的 `preflight.log` / `prepare_failure.json`，修复后选择新的实验目录重新准备。

准备完成后，在八卡可用时启动：

```bash
EXP=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202
nohup /home/data/wyk/envs/diffusion_planner/bin/python -u "$EXP/run.py" \
  --experiment "$EXP" \
  --python /home/data/wyk/envs/diffusion_planner/bin/python \
  --gpus 0,1,2,3,4,5,6,7 \
  > "$EXP/launch.log" 2>&1 < /dev/null &
tail -n 60 "$EXP/launch.log"
```

启动日志应显示：

```text
GPUs/processes=8 | global_batch=4096 microbatch/rank=512 accumulation=1
updates/epoch=231 | epoch budget=1058 | planned updates=244398
```

状态与训练日志：

```bash
EXP=/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202
cat "$EXP/runs/S10-G-b4096/score/status.json"
tail -n 60 "$EXP/runs/S10-G-b4096/score/console.log"
```

若训练中断，确认旧进程结束后，用相同 runner 命令增加 `--resume`，只恢复**这个新实验**的 `last.pt`。不要修改已准备目录中的代码或配置。若训练完整结束而导出被中断，用同一 runner 的 `--export-only` 仅校验并导出，不重跑训练。

## 完成与评测交接

最终权重：

```text
/home/data/wyk/outputs/score_aligned_1004/S10_G_batch4096_20261202/runs/S10-G-b4096/score/final_ema.pt
```

完成标准：`status.json` 中 `state=complete`、`epoch=1058`、`step=244398`，并且 `final_ema_export.json` 存在且导出校验通过。接手 agent 应记录实际 GPU 型号、耗时、最终验证 DSM、最终权重 hash。

后续评测建议使用现有 DP/Flow 同组协议：K=20、σ=0.1，先固定 γ=0.1、闭环 seed=20260922，分别报告 hard_R 与 random_R；不要用新训练权重与另一个 γ 的旧结果混比。继续使用匹配的 K0，对比旧 S10-G 最终 EMA 和新最终 EMA。训练脚本不会自动启动评测或扩展 γ/K 搜索。

## 本地与服务器验证边界

本变更提供预算/LR 回归测试、准备及 runner 的单元测试。提交端没有服务器数据、八卡或 PyTorch，不能声称跑过真实训练。服务器准备阶段会执行真实 CPU 预检；接手 agent 还应确认八卡首次更新成功、loss 有限、记录的有效 batch 与预算正确。
