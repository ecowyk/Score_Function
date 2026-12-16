# nuPlan 六格配对评测

此包只在独立评测节点运行。主机需挂载原 /home/data/wyk 共享目录，已有 nuPlan 数据、地图、devkit、各模型原生环境和以下训练资产。无需联网或重新训练。包内包含 GameFormer E20 第三方权重、原始神经网络和特征代码、Plan-R1 词表、评测与统计代码。不修改原先的训练、评测或权重目录。

## 启动

将 NuPlan_WSD6.zip 放到 /home/data/wyk，在空闲节点执行。默认使用 CUDA_VISIBLE_DEVICES 指定的 GPU，未设置时用 0 至 7。

```bash
cd /home/data/wyk
unzip -q NuPlan_WSD6.zip
cd NuPlan_WSD6
nohup bash start.sh > queue.log 2>&1 < /dev/null &
tail -f queue.log
```

退出 tail 可用 Ctrl+C。以下命令均在 NuPlan_WSD6 目录执行。前两条分别查看一次和每 15 秒刷新。最后一条只在原队列已退出时使用。

```bash
bash start.sh --status
bash start.sh --watch
nohup bash start.sh --resume >> queue.log 2>&1 < /dev/null &
```

启动时自动校验包、模型、评测配置及历史结果。可单独执行 bash start.sh --check-only 做 CPU 预检。若原 4 s 训练队列记录同一主机正在运行，脚本会退出。锁用于避免同一输出目录重复启动。Plan-R1 每卡 4 路，其他模型每卡 1 路。显存不足时可在续跑命令加 --r1-per-gpu 1。允许 --gpus 0,1,2,3 和 --max-cpus 64。

## 协议

按 Plan-R1 IL、UrbanDriver、PlanTF epoch 24、PDM-Open、PLUTO w/o refine、GameFormer 原始 ego head、Diffusion Planner 顺序执行。单种子 20260922。每个模型在 test14-hard 272、test14-random 261、val14 1118 上各跑 NR 和 R。用以往 DP 或 Flow 的 runner 和聚合报告固定 log 与 token，禁止重抽 random。每格 K0 原生输出，K20 使用冻结的 8 s S10-G-B4096-WSD E150 final EMA，80 点，σ=0.1，γ=0.1，投影航向。前六个模型的速度门控使用 1.5 m/s、前 10 步、all。DP 关闭门控，逐帧校验 K20 执行 20 步。

Plan-R1 沿用官方 IL pre-training.ckpt、pred_top_k=1。在原 planr1_hard_nr 中只读校验 72.1496 和 74.6140 这一对的模型、方法、首帧、原始报告、汇总和帧数。若找不到，只记录错误并继续其余模型，不重复评测这对。用 --r1-run 指定包含 summary.json 的旧目录。每个模型在首个新格子上先各跑一条 K0 和 K20 检查，不计入统计。共 42 对，复用 1 对，新跑 82 项正式仿真和 14 项单场景检查。

## 服务器资产

- 默认根目录 /home/data/wyk。使用 envs/diffusion_planner、envs/urbandriver、envs/plantf、envs/pluto 中的 bin/python。沿用 PlanR1_Hard_NR/checkpoints/pre-training.ckpt 和 PlanR1_Hard_NR/.r1_deps，另需 Diffusion-Planner、tuplan_garage、planTF、pluto 原代码和原权重。
- 读取 outputs/score_aligned_1004/S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd/score 中的 config.json、final_ema.pt 和记录的 DP 模型。可用 --score-dir 指定相同文件的目录。
- 默认从 dataset/nuplan/exp 下 friday_relay_1211、b4096_vmin0_rest8_1210、b4096_launch_gate_1210 的 inputs.json 读取场景来源。可用 --manifest /绝对路径/inputs.json。
- 旧四模型优先用 random_baselines_1025_v1/plan.json 内对应的原始模型配置和权重位置，另可读取各自 K0 仿真目录的 Hydra 配置。仅提取原生模型设置。若路径不同，在包外准备 JSON 文件，用 --overrides /绝对路径/paths.json 指定。键取 urban、plantf、pdm、pluto、gameformer、planr1、dp。所有模型都支持 python，旧四模型另支持 code、source、checkpoint、checkpoint_sha256，GameFormer 支持 checkpoint。示例仅用于修改默认路径。

```json
{"plantf":{"source":"/home/data/wyk/dataset/nuplan/exp/random_baselines_1025_v1/plan.json","python":"/home/data/wyk/envs/plantf/bin/python"}}
```

## 结果与恢复

默认输出 /home/data/wyk/dataset/nuplan/exp/nuplan_wsd6_1216。可用 --run-dir 换到独立目录，后续命令需带相同路径。summary.csv 为 0 到 100 分制，每行一对，delta 等于 K20 减 K0。summary.json 另含分项和首帧差异。pairs 下有逐场景 CSV。state.json 记录进度，具体问题看 queue.log 和每个任务的 console.log。单模型预检或仿真失败时继续独立模型，最终标记 incomplete，只有 42 对全部校验通过才标记 complete。--resume 会重新核对已通过的单个 K 的配置、场景、报告和审计。未完成的单项从头跑，独立建目录。通过检查的 K0 不随 K20 重跑。不要在运行中覆盖包或更换权重。
