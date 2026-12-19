# FlowDrive 4 秒多 seed 配对评测

在原来的 8 卡节点上，把 FlowDrive_Seeds.zip 放进 FlowDrive_DSM4s_K20 目录。压缩包只新增 scripts/flowdrive_seeds，沿用现有环境、模型、4 秒 DSM 的 WSD 最终 EMA 和数据。不需要重新训练。

## 启动和查看

原来 12 项 K20 还在跑时就能执行，原队列会按原顺序跑完。如果原队列已成功结束，脚本直接进入校验。

```bash
cd /home/data/wyk/FlowDrive_DSM4s_K20
python3 -m zipfile -e FlowDrive_Seeds.zip .
nohup bash scripts/flowdrive_seeds/run.sh > seeds.log 2>&1 < /dev/null &
```

在同一目录查看进度。Ctrl+C 只会退出查看。单次查看可去掉 --watch。

```bash
bash scripts/flowdrive_seeds/run.sh --status --watch
```

- waiting 表示已挂起等待。脚本每 15 秒检查原队列锁，等待期间不分配 GPU。原队列需要成功完成 12/12 K20、释放锁并通过结果复核。
- running 会显示当前任务、场景进度、已验证的正式任务数和两阶段的配对进度。REUSED 表示复用原始 seed 520 的 K20，RECHECK 表示恢复时重新验证已完成的任务。
- failed 时查看 `tail -n 60 seeds.log` 和对应的 console.log。原队列失败时先恢复原队列。确认多种子进程已退出并解决故障后，在原目录运行以下命令。脚本会重新核对完成项，保留未完成尝试的目录并为重试创建新目录。

```bash
nohup bash scripts/flowdrive_seeds/run.sh --resume >> seeds.log 2>&1 < /dev/null &
```

使用自定义实验路径时，启动、监控和恢复都附加原来的 --experiment 路径和 --root。默认解释器为 /home/data/wyk/envs/diffusion_planner/bin/python，可用 DSM_PYTHON 指定原环境。

## 顺序与配对

原队列的 12 个 K20 结果只读复核。每个阶段先执行对应方法的单场景检查，单场景结果不计入总分。

| 阶段 | 正式任务 | 新跑 | 复用原队列 |
| --- | --- | ---: | ---: |
| 1 | 逐格逐 seed 实测 K0，配对有门控 K20，阈值 1.5 m/s | 30 + 24 | 6 |
| 2 | 无门控 K20，阈值 0，和第一阶段同一份 K0 配对 | 24 | 6 |

第一阶段的 30 对全部验证成功后，第二阶段才允许开始，包含无门控单场景检查。两个阶段都按 random_NR、hard_NR、hard_R、random_R、val_NR、val_R 的顺序运行。每格固定原队列中的同一批 log 和 token，分别为 Random 261、Hard 272、Val 1118。正式任务逐项运行，沿用原计划中的 GPU 列表和 Ray 并发上限。默认每场景 0.125 GPU 和 2 CPU，120 线程、最多 60 路。

nuPlan 的 seed 固定为 20260922。FlowDrive 每帧重新设定采样随机数种子，因此对采样器使用 520、10520、20520、30520、40520，各自加上帧序号。相同场景下三路使用相同的采样种子。不同 seed 间隔 10000，以避免不同帧的种子重叠。这里评估的是固定模型和固定场景下的采样波动。原论文 K0 只在 paper_k0_reference 列展示。

## 结果

默认输出在 /home/data/wyk/outputs/score_aligned_1004/S10_G_flowdrive4s_b4096_wsd_20261216/flowdrive_multiseed/。每完成一个配对就更新下列表格，分数为百分制。

- per_seed.csv 给出实测 K0、两种 K20、各自相对同 seed K0 的差值、新增归零和救回数。第二阶段未完成的列留空。
- summary.csv 按格汇总。重点看 gated_delta_mean、gated_delta_std、gated_delta_wins 及 ungated 对应列。标准差基于逐 seed 配对差值计算。gated_minus_ungated 为有门控减无门控。n 和 n_ungated 分别表示两阶段已配对的 seed 数，最终每格均为 5。
- pairs/ 下保存逐场景比较。mismatches 记录同 seed 下精修前首帧轨迹哈希不同的场景数。非零时会告警并保留结果，可查对应 record.json 中的 mismatch_tokens。闭环中后续状态可能因精修而分叉。
