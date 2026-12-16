# FlowDrive 在 nuPlan Test14-hard 上的 K0 复现

用[官方版本](https://github.com/einsteinguang/flow_drive_planner/tree/06f941e3681a6a508b3e0e09ec35e2256ac26771)及其预训练权重，评测纯学习的 FlowDrive。选 `post_mode=0`，单轨迹，8 步 Euler。每个场景从第 0 帧重新按 `520 + iteration` 设置采样种子，nuPlan 外层种子为 `20260922`。保留原生 4 秒、40 个未来点，含当前帧共 41 个状态。不补到 8 秒，不使用 PDM、规则后处理或本项目的 Score。

[论文表 1](https://arxiv.org/pdf/2509.21961#page=8) 的 Test14-hard 参考分为 NR **77.86**、R **73.09**。FlowDrive* 含引导和后处理，FlowDrive− 使用另一套训练采样策略。这里只对照不带符号的 FlowDrive。发布的权重能否达到论文分数要由闭环评测确认。

## 在服务器运行

在仓库根目录执行。按可用 GPU 修改卡号。脚本前台运行，建议放在 tmux 中。

```bash
bash scripts/flowdrive_k0/start.sh --gpus 0,1,2,3,4,5,6,7
```

1. 检查开发环境、测试数据库、地图、权重、CPU 模型加载、调度器、GPU 数及两套仿真配置。
2. 在第一张卡用同一个场景依次跑 NR、R 闭环并核对报告。任一步失败都会停止队列。
3. 依次跑全量 NR 和 R，各 272 个场景。使用单节点 Ray，每个仿真 1 GPU、2 CPU。试跑不会计入全量分数。

也可以按需单独执行以下命令。每次仿真产生一个新目录，`--full` 跳过试跑。

```bash
bash scripts/flowdrive_k0/start.sh --check-only
bash scripts/flowdrive_k0/start.sh --smoke --gpus 0
bash scripts/flowdrive_k0/start.sh --full --mode NR --gpus 0,1,2,3
bash scripts/flowdrive_k0/start.sh --full --mode R --gpus 0,1,2,3
```

## 环境和权重

默认使用 `/home/data/wyk/envs/diffusion_planner/bin/python`。可用 `FD_PYTHON` 指定其他解释器的绝对路径。不安装依赖，不改现有 nuPlan 或 DP 文件。推理适配见 [vendor/NOTICE.md](vendor/NOTICE.md)。不依赖上游训练组件、MLflow 和 tuPlan Garage。仍需 nuPlan 开发环境、PyTorch、timm、Shapely 2、SciPy、PyYAML、Ray 与 PyArrow。

根目录默认是 `/home/data/wyk`，可用 `--root` 修改。下列环境变量优先。修改根目录不会自动切换 Python。

| 变量 | 默认位置 |
| --- | --- |
| NUPLAN_DEVKIT_ROOT | `<root>/nuplan-devkit` |
| NUPLAN_DATA_ROOT | `<root>/dataset/nuplan`，测试库在其下 `nuplan-v1.1/test` 或 `nuplan-v1.1/splits/test` |
| NUPLAN_MAPS_ROOT | `<data>/maps` |
| NUPLAN_EXP_ROOT | `<data>/exp` |

默认权重缺失时自动下载到 `<root>/checkpoints/flowdrive/flow_drive_model.pth`。如果服务器代理返回 407，可在能访问 GitHub 的机器上[下载同一权重](https://raw.githubusercontent.com/einsteinguang/flow_drive_planner/06f941e3681a6a508b3e0e09ec35e2256ac26771/flow_drive/checkpoint/flow_drive_model.pth)，传到服务器，用 `--checkpoint /absolute/path/flow_drive_model.pth` 指定。显式指定时只读本地文件。

脚本校验 22,207,254 字节及 Git blob `6c370226e8728e120f6124518e088beb4feb6622`，已有文件校验失败时不会覆盖。编码器与解码器的 EMA 张量数量、形状、类型和有限性都会检查。

## 查看进度和结果

```bash
python3 scripts/flowdrive_k0/status.py
```

默认显示最近的队列。可将启动时打印的 RUN_DIR 路径作为第一个参数。状态中的 `first frames` 只统计产生首帧的场景，即便达到 272 仍要等 `verified`。

- 队列位于 `$NUPLAN_EXP_ROOT/flowdrive_k0/<时间戳>_<随机后缀>/`。每个阶段通过后，`summary.json` 更新得分、零分场景数、八项子指标均值和全量相对论文的差值。单位为百分制，差值为实测减论文。
- 每个阶段在 `<smoke|full>/<challenge>/test14-hard/` 下保留 `console.log`、`protocol.json`、`launch/config.yaml`、`audit/`、nuPlan 原始输出和通过核验后的 `result.json`。
- 使用与 DP 一致的官方 272 个 Hard token。runner 和聚合结果的 log/token 必须一一对应且无失败，NR/R 同阶段的配对必须一致。以 nuPlan 的 `final_score × 100` 计分并用逐场景均值核验。
- 仿真适配器只从场景对象读取名称作审计标识。模型使用当前可用的历史、地图、路线和交通灯，不读取未来真值。首帧检查时间戳、种子、轨迹长度和采样步数。同队列的试跑与全量会比对相同场景的首帧轨迹哈希。字节不一致时会警告，需进一步检查硬件或浮点差异。
- 外层种子变化不会覆盖逐帧种子。本次只测官方采样设置，不能当作多 seed 实验。

离线测试可用 `python3 -B -m unittest discover -s scripts/flowdrive_k0 -v`。测试使用模拟报告和子进程，不会运行真实仿真。
