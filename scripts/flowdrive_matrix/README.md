# FlowDrive 六组 K0 / K20 闭环实验

如需在 4 秒 DSM 训练后自动评测两轮 K20，使用 [训练及评测统一入口](../flowdrive_dsm4s/README.md)。下文的独立矩阵入口会运行部分 K0。

适用于已复现 FlowDrive K0 的服务器。独立目录使用相同 K0 源码和已有权重，保留旧结果。离线包从已有的 `/home/data/wyk/FlowDrive_K0/checkpoints/flow_drive_model.pth` 读取权重，不尝试下载。

## 运行

**升级后首次运行请省略 `--resume`，创建新队列。** 旧的 Hard K0 结果通过校验后仍可复用。新版本会重新运行 K20，原目录及其结果保留。

在仓库根目录执行。建议在 tmux 中运行第一条命令，另开终端使用第二条。

```bash
bash scripts/flowdrive_matrix/run.sh --gpus 0,1,2,3,4,5,6,7
bash scripts/flowdrive_matrix/run.sh --status --watch 10
```

- 默认使用 `/home/data/wyk/envs/diffusion_planner/bin/python`，可用 `FD_PYTHON` 覆盖。沿用 `NUPLAN_DEVKIT_ROOT`、`NUPLAN_DATA_ROOT`、`NUPLAN_MAPS_ROOT`、`NUPLAN_EXP_ROOT`。数据根默认 `/home/data/wyk/dataset/nuplan`。
- 如果同节点仍有旧 Hard 队列，启动器会等待可见的旧进程结束，每 60 秒检查一次。多节点共享输出时，先确认另一节点已写完结果。用独立队列锁避免重复启动。本脚本不会停止其他进程。
- 资源沿用此前的 Flow 快配置。单场景 0.125 GPU、2 CPU，8 卡且 CPU 配额充足时 Ray 最多 120 个 CPU 调度槽，理论上限 60 场并行。GPU 份额不限制显存。显存不足时降低到 `--per-gpu 4`，CPU 可通过 `--cpu-limit 64` 设上限。
- `--check-only` 在 CPU 检查权重、场景归档和配置，不启动仿真。默认运行也会先做这些检查。独立的单场景 Hard NR K20 试跑使用第一张卡，不计入全量。默认按 Hard、Random、Val 的顺序运行，每个 split 先 NR 后 R。
- 修复版队列中断后，将 `RUN_DIR` 设为该队列启动时打印的绝对路径，再执行 `bash scripts/flowdrive_matrix/run.sh --resume "$RUN_DIR" --gpus 0,1,2,3,4,5,6,7`。将重新读取并核验已完成的结果，未完成的一整项会在新目录重跑，保留中断目录。支持调整并发。省略 `--resume` 时创建新队列。
- 首次运行会等前置检查完成后再写入 `plan.json`。查看特定队列可使用 `--status --run-dir /absolute/RUN_DIR --watch 10`。监控器退出不影响仿真。

## 原生 4 秒 DSM 评测

在原生 40 步模型训练完成并导出最终 EMA 后，手动使用 `--native-4s`。先在 CPU 上检查，以下命令不会启动仿真。

```bash
bash scripts/flowdrive_matrix/run.sh --native-4s --check-only
```

默认权重目录是 `<root>/outputs/score_aligned_1004/S10_G_flowdrive4s_b4096_wsd_20261216/runs/S10-G-b4096-wsd/score`，可以通过 `--score-dir` 指定包含 `config.json` 和 `final_ema.pt` 的其他目录。模型必须在 40 步上训练，位置编码为 `[1,40,192]`，导出信息须包含 `native_horizon_steps=40` 和 `sample_interval_s=0.1`。加载时不截取位置编码，遇到 80 步权重直接报错。省略 `--native-4s` 时沿用原有 80 步模型的前 40 点适配。

需要正式评测时移除 `--check-only`。原生结果写入 `$NUPLAN_EXP_ROOT/flowdrive_matrix_native4s/`，K20 协议与首帧审计标记为 `native40`。用 `bash scripts/flowdrive_matrix/run.sh --status --native-4s` 查看进度。恢复时使用 `--native-4s --resume latest` 并沿用原权重路径。两种模式独立查找各自最新的队列。

## 复用和配对

| 阶段 | 每项场景数 | K0 | K20 |
| --- | ---: | --- | --- |
| Test14-hard NR、R | 272 | 独立查找和核验各自最近的完成结果 | 新跑 |
| Test14-random NR、R | 261 | 新跑 | 新跑 |
| Val14 NR、R | 1118 | 新跑 | 新跑 |

- 旧 Hard 结果来自 `$NUPLAN_EXP_ROOT/flowdrive_k0/*/full/<challenge>/test14-hard/`。可以通过 `--hard-root` 只查询某一次旧队列的 RUN_DIR。不使用 smoke 或仅有日志的结果。缺少对应模式完成回执时补跑该项，已有回执但校验失败时立即报错。不会将论文数字当成实测值。
- 逐一比较原始权重哈希、模型设置、仿真配置、首帧审计、runner、官方聚合报告与场景键。旧结果只读。所有配对要求 log_name 和 token 完全一致，全部成功。Hard 两组都通过则新增 10 次全量仿真，共 6060 个场景执行，另外试跑 1 个场景。
- 使用 `$NUPLAN_EXP_ROOT/friday_relay_1211/inputs.json` 定位历史 DP 或 Flow 评测的样本。如果缺失，查找 `b4096_vmin0_rest8_1210` 和 `b4096_launch_gate_1210`。可用 `--manifest` 指定同格式清单。只读取历史 K0 的配对键和路径，当前得分全部来自 FlowDrive。Random 的原始 YAML 没有固定 token，必须按历史 261 个样本锁定。Hard 和 Val 同时验证官方 token 指纹。
- 三个划分文件来自 [FlowDrive 06f941e](https://github.com/einsteinguang/flow_drive_planner/tree/06f941e3681a6a508b3e0e09ec35e2256ac26771/flow_drive/config/scenario_filter)，已和 DP a3a621f 比较 Git blob。来源及许可证见 [NOTICE](../flowdrive_k0/vendor/NOTICE.md) 和 [LICENSE](../flowdrive_k0/vendor/LICENSE)。

## 精修协议与适用范围

沿用 FlowDrive 原始采样，每个场景从第 0 帧重新计数，逐帧种子 520 + iteration，8 步 Euler，post_mode=0。外层 nuPlan seed 为 20260922，不使用 Flow Planner 的 CFG。K0 直接走已验证的 FlowDriveRaw。K20 在同一时刻用原生局部后轴 xy/yaw 提案转换出 xy/cos/sin，采用冻结 DP 的归一化统计、场景编码和路线编码，不调用 DP 采样器。

默认使用单层 S10-G-B4096-WSD 的 E150、step 34650、final EMA。默认目录为 `/home/data/wyk/outputs/score_aligned_1004/S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd/score`，需已有 `config.json`、`final_ema.pt` 及训练时使用的 DP 源码和权重。用 `--score-dir` 可以指定同版权重目录。FlowDrive 权重可用 `--checkpoint` 指定。

- 原 Score 在 8 秒、80 点上训练。严格加载完整权重并冻结后，只在独立推理实例取时间位置编码前 40 项，保留原来 0.1 秒间隔及 FlowDrive 的 4 秒输出时域。卷积在第 40 点形成新边界，时间注意力只覆盖 40 点。这是未经重训的短时域适配，不能视为取 80 点输出的前半段，也不能据此声称精确学到了 4 秒边缘分布的 score。
- 原样调用项目 `refine_ego`，K=20，γ=0.1，σ=0.1，航向投影开启，进度投影和近端渐变关闭。原始轨迹前 10 点平均路径速度低于 1.5 m/s 时整帧跳过，直接返回原始提案。预检分别测试静止跳过和运动 20 步两条路径。
- 核对 K0 首帧与 K20 首帧精修前的提案哈希。若字节有差异，会打印警告并记录 token，需复核硬件与数值差异；该项不会自动丢弃。后续帧受闭环反馈影响，不要求相同。

## K20 空洞卷积与数值检查

FlowDrive 逐帧设置 `cudnn.deterministic=True`。在 PyTorch 2.0.0+cu118、cuDNN 8.7 上，Score 的空洞卷积可能退回 `SlowDilated2d`。评测仅对 FlowDrive 冻结 Score 实例中 `dilation > 1` 的 GPU 时序卷积对使用局部 cuDNN 设置，开启 cuDNN，关闭 `deterministic`、`benchmark` 和 `allow_tf32`。退出时恢复原设置。设置作用于整个进程，依赖每个 Ray worker 串行执行场景。FlowDrive 原生采样、DP 条件编码、低速门控、K0 和训练路径保持原设置。

K20 的协议和首帧审计记录 `score_conv=dilated_cudnn_fp32_v1`。该设置允许使用非确定性算法，无法保证逐位一致。恢复时会拒绝不匹配的旧 K20 协议。

正式评测前，Hard NR 单场景试跑会对同一输入运行原版和修复版 K20，并重复修复版。若首帧被低速门控跳过，检查改用真实场景条件和一条合成的 3 m/s 直行轨迹（`moving_probe_real_context`）。该轨迹仅用于检查，不进入仿真。

主终端打印 `K20 CONV CHECK`，试跑目录保存 `conv_check.json`。其中 `baseline_ms` 和 `fast_ms` 只计完整精修的耗时，不计原生采样和条件编码。`max_xy_m` 与 `max_yaw_rad` 分别是最大位置与航向差，`repeat_equal` 标记两次修复版输出是否逐位相同。后端选择接口不可用时显示 `unknown`。

如果新旧路径或重复运行之间的位置误差超过 1 mm、航向误差超过 0.0001 rad，或检查发现仍使用慢速空洞卷积、未完成 20 步、设置未恢复，试跑会停止。请查看试跑的 `console.log` 和已生成的 `conv_check.json`。单个输入的检查结果不能保证完整闭环的数值一致性或吞吐量。CPU 预检 `--check-only` 不运行此 GPU 检查。

## 输出

默认 `/home/data/wyk/dataset/nuplan/exp/flowdrive_matrix/<RUN_DIR>/`。每完成一组就更新 `summary.csv` 和 `summary.json`。分数为百分制，delta 等于 K20 减 K0。包括各场景变化、归零和救回数、八项指标，以及按全部帧统计的 skip_rate。每组详情见 `pairs/<key>.csv` 和 `pairs/<key>_audit.json`。每次仿真单独保存协议、Hydra 配置、日志、首帧审计、逐场景结果与官方报告。

离线测试命令为 `python3 -B -m unittest discover -s scripts/flowdrive_matrix -v`。测试用模拟读写覆盖队列、失败恢复和配对。真实推理与 nuPlan 仿真在服务器启动时执行。
