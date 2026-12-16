# 原生 4 秒 S10-G-B4096-WSD 训练与 FlowDrive K20 评测

每个时间步 0.1 秒，DSM 目标是未来 0.1 至 4.0 秒的 40 个自车后轴状态。每个状态为归一化的 x、y、cos θ、sin θ。复用 nuPlan 的数据划分、80 步缓存、原始 NPZ、DP 的配对增强、冻结场景及路线编码器。增强和归一化完成后，训练只对前 40 点加噪、前向并计算 DSM。验证也只取前 40 点，用固定的 token 噪声，分母按实际元素数统计。位置参数从初始化起就是 [1,40,192]。

一次启动会依次完成 DSM 主训、WSD 退火、导出最终 EMA、六组有速度门控的 K20、六组无速度门控的 K20。K0 直接引用论文，无需单独仿真。无需启动旧版矩阵脚本。

## 在空闲 8 卡节点启动

在能访问相同 /home/data/wyk 共享目录的空闲节点运行。建议用 tmux 保持长时间训练。压缩包和 GitHub 分支均可在根目录执行下面的启动命令。

```bash
cd /home/data/wyk
python3 -m zipfile -e FlowDrive_DSM4s_K20.zip .
cd FlowDrive_DSM4s_K20
bash scripts/flowdrive_dsm4s/run.sh
```

默认使用 /home/data/wyk/envs/diffusion_planner/bin/python。可用 DSM_PYTHON 覆盖。默认使用 CUDA_VISIBLE_DEVICES，未设置时使用 0 至 7。可显式传入 --gpus 0,1,2,3,4,5,6,7。训练入口用 torchrun 的单节点模式，不连接已有 Ray、DDP 或闭环队列。训练进程退出后才使用同一批 GPU 开始仿真，任何阶段失败则停止。

原来的 DP、nuPlan 环境和数据需要已在节点可用。默认读取 /home/data/wyk/outputs/score_aligned_1004/S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd/score/ 下的 config.json、provenance.json，并根据其中的 init_from_checkpoint 路径定位原 B4096 主训的 config.json。启动器复制两份配置，沿用原始种子、增强和验证设置。只改模型时域、输出路径和退火初始化来源。无需加载原 8 秒模型参数。

--root 可更换共享根目录，--reference-score 可指定 8 秒 WSD 的 score 目录，--experiment 可更换新实验路径。原有配置中的绝对路径仍需可读。离线包包含官方 FlowDrive 第 110 轮权重。在 GitHub 源码目录运行时，可沿用 /home/data/wyk/FlowDrive_K0/checkpoints/flow_drive_model.pth 或传 --checkpoint。首次启动会先核验 FlowDrive 权重和原有 DP 或 Flow 的场景清单，再检查模型、训练和验证缓存、DP 身份与原始数据，并在首卡抽两个真实训练样本做一次前后向，随后重新启动正式训练。只想检查时追加 --check-only。

| 阶段 | 初始化 | 训练 | 学习率 | 验证间隔 |
| --- | --- | --- | --- | --- |
| S10-G-b4096 | 新建单层 40 步 G 分支 | 1058 轮，244398 步 | 5e-5 预热到 5e-4 后恒定，沿用每参考轮 462 步的预热 | 2 轮 |
| S10-G-b4096-wsd | 本次主训最终 last.pt 的 raw、EMA、AdamW 状态 | 150 轮，34650 步 | 5e-4 余弦降至 1e-5 | 5 轮 |

每轮 231 次更新，全局批量 4096，每卡 512，无梯度累积。训练集 947912 帧，σ=0.1，EMA 衰减 0.999。两个阶段合计 279048 次优化器更新。退火阶段重置阶段步数并使用原版 WSD 的种子。两个阶段都导出各自最后一轮的 EMA。

## 监控与恢复

在压缩包解压后的根目录中另开终端查看进度。Ctrl+C 仅退出监控。

```bash
bash scripts/flowdrive_dsm4s/run.sh --status --watch
```

中断后保留原目录和原训练源码，运行下面命令。若调用时使用过自定义路径，恢复时传入相同参数。完成的主训会重新核验，当前阶段从最近保存的 last.pt 恢复。首个检查点前中断时保留原日志并重新初始化该阶段。切勿在训练目录内解压其他版本。

```bash
bash scripts/flowdrive_dsm4s/run.sh --resume
```

实验目录为 /home/data/wyk/outputs/score_aligned_1004/S10_G_flowdrive4s_b4096_wsd_20261216/。其中 plan.json 记录两阶段配置，queue.json 记录整体状态，runs 下的两个 score 目录分别保存 console.log、status.json、history.json、last.pt、best.pt 和 final_ema.pt。

## 评测协议和结果

队列读取本次实验的 runs/S10-G-b4096-wsd/score/final_ema.pt。它要求两个阶段的状态、最终轮数、步数和 EMA 哈希一致。4 秒模型使用原生 40 点，γ=0.1、σ=0.1、K=20。冻结 DP 条件编码器，沿用原始 FlowDrive 单轨迹采样、post_mode=0、nuPlan seed 20260922。

第一轮对原始提案的前 10 点计算全程平均路径速度，低于 1.5 m/s 时整帧跳过精修。第二轮阈值设为 0，所有帧含静止帧都执行 20 步，跳过数必须为 0。每轮先用一个 Hard NR 场景检查卷积和数值，再按表中顺序完成全部六项。两次检查均不计入 6604 次正式场景执行。

| 顺序 | 划分和模式 | 每轮场景 | 官方 K0 |
| --- | --- | ---: | ---: |
| 1 | Test14-hard NR | 272 | 77.86 |
| 2 | Test14-hard R | 272 | 73.09 |
| 3 | Test14-random NR | 261 | 91.02 |
| 4 | Test14-random R | 261 | 87.28 |
| 5 | Val14 NR | 1118 | 91.21 |
| 6 | Val14 R | 1118 | 85.37 |

官方分来自 [FlowDrive 论文表 1](https://arxiv.org/pdf/2509.21961#page=8) 的 FlowDrive (ours) 行，未使用额外后处理。两轮 K20 都沿用本项目同一批场景。仅用旧 DP 或 Flow 的报告确定 log_name 和 token，默认从 nuPlan exp 下的 friday_relay_1211、b4096_vmin0_rest8_1210 或 b4096_launch_gate_1210 读取 inputs.json，也可以用 --manifest 指定。Random 采用本地固定的 261 个场景，无法确认与论文 Test14 逐一相同。与官方分的差值只供参考，不作逐场景配对。

仿真沿用原 FlowDrive 的资源设置，每场景 0.125 GPU、2 CPU，最多同时 60 个场景。根据 CPU 配额自动下调。可用 --per-gpu 4 或 --cpu-limit 64 限制并发，不影响训练批量。

统一监控命令会从训练自动切换到仿真，展示核验通过的任务数、当前场景的首帧数和仿真日志数。启动后如需断点恢复，使用同一条 --resume 命令。若训练已完成，先核对 EMA，再核验已有仿真结果。中断的一项会在新目录重跑，之前的文件保留。

结果在上述实验目录的 flowdrive_k20/ 下。summary.csv 和 summary.json 每完成一项更新一次，gated_minus_paper 和 ungated_minus_paper 为相对官方分的参考差值。gated_minus_ungated 为有门控减无门控的配对差值。pairs/ 下每组一个 CSV，记录逐场景的两轮 K20 分数和八项指标。首次提案哈希存在差异时，summary.json 列出相关 token 以供复查。
