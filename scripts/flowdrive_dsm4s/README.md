# FlowDrive 的 4 秒 S10-G-B4096-WSD 训练

每个时间步 0.1 秒，DSM 目标是未来 0.1 至 4.0 秒的 40 个自车后轴状态。每个状态为归一化的 x、y、cos θ、sin θ。复用 nuPlan 的数据划分、80 步缓存、原始 NPZ、DP 的配对增强、冻结场景及路线编码器。增强和归一化完成后，训练只对前 40 点加噪、前向并计算 DSM。验证也只取前 40 点，用固定的 token 噪声，分母按实际元素数统计。位置参数从初始化起就是 [1,40,192]。

## 在另一台 8 卡节点启动

在能访问相同 /home/data/wyk 共享目录的空闲节点运行。建议用 tmux 保持长时间训练。压缩包和 GitHub 分支均可在根目录执行下面的启动命令。

```bash
cd /home/data/wyk
tar -xzf FlowDrive_DSM4s.tar.gz
cd FlowDrive_DSM4s
bash scripts/flowdrive_dsm4s/run.sh
```

默认使用 /home/data/wyk/envs/diffusion_planner/bin/python。可用 DSM_PYTHON 覆盖。默认使用 CUDA_VISIBLE_DEVICES，未设置时使用 0 至 7。可显式传入 --gpus 0,1,2,3,4,5,6,7。训练入口用 torchrun 的单节点模式，不连接已有 Ray、DDP 或闭环队列。只会训练和导出权重。

原来的 DP、nuPlan 环境和数据需要已在节点可用。默认读取 /home/data/wyk/outputs/score_aligned_1004/S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd/score/ 下的 config.json、provenance.json，并根据其中的 init_from_checkpoint 路径定位原 B4096 主训的 config.json。启动器复制两份配置，沿用原始种子、增强和验证设置。只改模型时域、输出路径和退火初始化来源。无需加载原 8 秒模型参数。

--root 可更换共享根目录，--reference-score 可指定 8 秒 WSD 的 score 目录，--experiment 可更换新实验路径。原有配置中的绝对路径仍需可读。首次启动自动检查模型、训练和验证缓存、DP 身份与原始数据，并在首卡抽两个真实训练样本做一次前后向，随后重新启动正式训练。只想检查时追加 --check-only。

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

## 训练完成后的独立检查

最终模型位于 runs/S10-G-b4096-wsd/score/final_ema.pt。以下命令只检查 FlowDrive 条件和权重，需要已有的 FlowDrive K0 资产及仿真数据。正式评测另行启动，见 scripts/flowdrive_matrix/README.md。

```bash
bash scripts/flowdrive_matrix/run.sh --native-4s --check-only
```

启用 --native-4s 会严格加载 40 步模型。省略此选项时保留原 8 秒模型截取前 40 点的实验。两者的结果目录和恢复入口独立。
