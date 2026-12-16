# Plan-R1 预训练模型的 nuPlan hard NR 配对评测

只运行 test14-hard 的 closed-loop non-reactive，共 272 个场景，单 seed 20260922。使用 [Plan-R1 官方源码](https://github.com/XiaolongTang23/Plan-R1/tree/23bc54433599002f275c18b88cf261ab5e87d775) 的预训练预测分支，固定 pred_top_k=1。禁用 RL 微调模型、奖励打分和候选重排。评测不会训练模型或修改现有 DP、Flow 和 Score 权重。

## 在服务器启动

下载包解压到 /home/data/wyk/PlanR1_Hard_NR 后执行下列命令。使用 GitHub 分支时在仓库根目录执行同一条 bash 命令。

```bash
cd /home/data/wyk/PlanR1_Hard_NR
bash scripts/planr1_hard/run.sh
```

首次执行会验证模型并依次进行 1 场景 K0、1 场景 K20、全量 K0、全量 K20。预检场景包含在正式的 272 个场景中，预检得分不计入汇总。建议在 tmux 中运行。

- 默认解释器为 /home/data/wyk/envs/diffusion_planner/bin/python，可通过 R1_PYTHON 指定。原有环境需要 torch、nuplan-devkit、Ray、pyarrow 和 DP 依赖。模型不依赖 Plan-R1 的训练环境。
- 默认使用 CUDA_VISIBLE_DEVICES，可见列表未设置时使用 0 至 7。每卡最多 4 路，每路 2 CPU，并发按 CPU 配额下调。预检仿真仅使用第一张卡。可追加 `--gpus 0,1 --per-gpu 2`。
- 默认根目录 /home/data/wyk 下需已有 nuplan-devkit、dataset/nuplan/maps，以及 dataset/nuplan/nuplan-v1.1/test 或 splits/test 数据库。支持 --root、NUPLAN_DEVKIT_ROOT、NUPLAN_DATA_ROOT、NUPLAN_MAPS_ROOT 和 NUPLAN_EXP_ROOT。
- 默认使用 /home/data/wyk/outputs/score_aligned_1004/S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd/score 内的 config.json 和 final_ema.pt。可用 --score-dir 指定该目录。原始 DP 代码和权重路径读取自此配置。
- 只做 CPU 权重加载、Score 静止和运动输入检查、Hydra 配置检查可追加 `--check-only`。首个 GPU 场景才会运行真实原生预测。

## 权重和依赖

[官方 pre-training.ckpt](https://drive.google.com/file/d/10ceLBFefi5C-2h11Fh0_imZ4Yw6zzpyR/view?usp=drivesdk) 为 81,310,520 字节，SHA256 为 f946db64de9bd1a71d5b0f5d304b5d5bf5f9551aab8f0b35d9eae7d8d651dd1e。加载前检查大小、摘要和 PyTorch ZIP。已有错误文件时会终止，避免覆盖。可用 --checkpoint 显式指定路径。

优先查找包内 checkpoints/pre-training.ckpt、解压目录的上一级和 /home/data/wyk/pre-training.ckpt。缺失时会尝试从官方 Google Drive 下载。PyG 已安装则复用，缺少时优先读本地源码包，否则用 pip 获取 torch-geometric==2.3.1。新增依赖安装到本目录的 .r1_deps 中，保留原 Python 环境。

若服务器无法联网，先在能联网的电脑下载权重以及缺少的 [torch_geometric-2.3.1.tar.gz](https://files.pythonhosted.org/packages/06/a5/9f5af849c4185da5ea55f70ef17e23f93355cd4e989d82cfc8ba2d8747af/torch_geometric-2.3.1.tar.gz)，保持原文件名，上传至 /home/data/wyk/。无需解压 PyG 源码包。指定 --offline 禁止远程获取。安装本地源码包依赖环境里的 pip、setuptools、wheel。PyG 运行依赖包括 tqdm、numpy、scipy、jinja2、requests、pyparsing、scikit-learn 和 psutil。启动器不会升级 torch 或安装 CUDA 扩展。

## 两组轨迹的处理

| 设置 | 操作 |
| --- | --- |
| K0 | 直接返回官方预测的 8 秒、16 个未来点的原生轨迹，保留原来 nuPlan 的状态构造。 |
| K20 | 从同一原生轨迹按后轴位姿每 0.1 秒采样，得到 80 个未来点。使用冻结的 DP 场景及路线编码器和单层 S10-G-B4096-WSD E150 的 EMA，σ=0.1、γ=0.1、航向投影，执行 20 步。前 10 步计划速度低于 1.5 m/s 时返回原生轨迹。 |

未调用 DP 采样器。首帧核验比较两次运行中原生轨迹的时间戳、后轴坐标和航向。通过阈值分别为 1e-5 m 和 1e-5 rad。之后两组会沿各自的闭环状态独立重规划。K20 生效时控制器接收 80 个未来点。该差值包含轨迹重采样和状态重建的影响，暂未单独运行重采样对照组。

## 查看进度及恢复

```bash
bash scripts/planr1_hard/run.sh --status
bash scripts/planr1_hard/run.sh --status --watch
bash scripts/planr1_hard/run.sh --resume latest
```

--status 和 --resume 也可传具体运行目录。恢复会核验路径、权重、版本和协议，重读已完成阶段的原始 parquet 与审计文件。未完成阶段在新目录从头运行，可用 --per-gpu 调低并发。若先前使用了自定义路径，恢复时沿用这些参数。只有通过全部校验才使用汇总分数。

默认结果目录为 /home/data/wyk/dataset/nuplan/exp/planr1_hard_nr/ 下的时间戳子目录。各阶段包含 console.log、audit、runner_report.parquet、aggregator_metric 和 result.json。进度里的首帧数与 planner 报告数仅反映仿真进度。正式结果按 log_name 和 token 完整配对，要求 272/272、零失败、首帧一致。summary.json 提供 0–100 分制的 K0、K20、差值、子指标、新增归零和救回归零数量。paired.csv 是逐场景明细。first_frame.json 记录两组原生首帧的最大误差。

## 本地离线测试

```bash
cd scripts/planr1_hard
python3 -B -m unittest test_assets test_protocol test_metrics test_queue
```

测试使用模拟网络、Hydra、仿真输出和 parquet 数据，覆盖场景列表、时间网格、配对、异常拦截和断点恢复。服务器仍需通过真实模型和首场景预检。
