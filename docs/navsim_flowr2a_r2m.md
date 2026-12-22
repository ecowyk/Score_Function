# NAVSIM v1 · 使用冻结的 FlowR2A 编码器训练 R2m

这组实验检验更换场景条件后，原来的 score 分支能否继续提升 DD 和 TrajDiff 的轨迹。两组评测复用相同的第 100 轮 EMA 权重。每个 planner 都从历史评测保存的逐场景 K0 开始，按相同的 20 步更新规则精修。

## 在服务器启动

在单台 8 卡节点执行。命令为代码和实验结果各建一个独立目录，历史实验保持原样。

```bash
cd /home/data/wyk
git clone --single-branch --branch codex/navsim-flowr2a-r2m-1222 https://github.com/ecowyk/Score_Function.git Score_Function_NAVSIM_FlowR2A
cd /home/data/wyk/Score_Function_NAVSIM_FlowR2A
nohup python3 -u scripts/run_navsim_flowr2a.py run >> flowr2a.log 2>&1 < /dev/null &
echo $!
tail -f flowr2a.log
```

`run` 已包含预检。按 Ctrl+C 可退出日志查看，后台任务继续。重新登录后执行以下命令查看进度。

```bash
cd /home/data/wyk/Score_Function_NAVSIM_FlowR2A
python3 scripts/run_navsim_flowr2a.py status
tail -n 60 flowr2a.log
```

若进程已退出，排除报错原因后，在同一目录重新执行上面的 `nohup` 命令。启动器检查目录锁。缓存从已校验的日志分片继续，训练从最后一个完整 epoch 继续，评测从每个分片中最后一个完整且校验通过的场景继续。训练完成后检查 `final_ema.pt` 的摘要，跳过已完成的训练。保持 GPU 数、缓存批大小和代码版本一致。独立实验用新的 `--output`。

## 环境和路径

默认工作根目录为 `/home/data/wyk`，可用 `--root` 修改。下表为相对该根目录的路径。

| 选项 | 默认位置 | 作用 |
| --- | --- | --- |
| `--python` | `envs/chainflow/bin/python`，缺失时用启动解释器 | 训练和 NAVSIM v1 评分 |
| `--cache-python` | 同 `--python` | 运行 FlowR2A 特征提取，允许换用兼容的独立环境 |
| `--flow-root` | `FlowR2A` | 上游特征构建和编码器源码 |
| `--checkpoint` | `FlowR2A/ckpts/flowr2a_s2.ckpt` | 官方 Stage 2 权重 |
| `--data-root` | `dataset/navsim` | 包含 `navsim_logs/{trainval,test}` 与 `sensor_blobs/{trainval,test}` |
| `--exp-root` | `dataset/navsim/exp` | 旧评测归档的查找目录 |
| `--metric-cache` | `dataset/navsim/exp/metric_cache` | 原始 NAVSIM v1 评分文件和 metadata |
| `--eval-devkit` | `ChainFlow-VLA`，缺失时尝试 `DiffusionDrive` | 只使用 NAVSIM v1 评分代码 |
| `--output` | `dataset/navsim/exp/flowr2a_r2m_b512_e100` | 新缓存、训练和评测 |

启动器不修改 Python 环境。预期服务器已有 CUDA 版 PyTorch、torchvision、timm、OpenCV、PyYAML、nuPlan devkit、NAVSIM 及相应的传感器和评分依赖。默认将 `/home/data/wyk/nuplan-devkit` 加入模块路径。缓存和评分分别在不同子进程中加载各自的 NAVSIM。训练无需读取旧的 VLM 缓存。建议至少预留 12 GiB，分片和合并后的缓存各约 3.6 GiB。

当源码目录或权重缺失时，启动器用 git 获取 [FlowR2A 固定版本](https://github.com/hku-sail/FlowR2A/tree/f4231a2ca12db9127e6b3712e33a60ee3ff2ebd9)，用 curl 下载[官方 Stage 2 权重](https://huggingface.co/lixirui142/FlowR2A/blob/main/flowr2a_s2.ckpt)。支持环境变量 `HF_ENDPOINT`。已有文件只读校验，权重 SHA-256 为 `85ac10144768581b83ae4ac5bcba3e8d51e31bd921005ec590bfb35bdcc8eb90`。无网络环境可提前放好两项资源并加 `--offline`。如需指定其他目录，请同时设置 `--flow-root` 和 `--checkpoint`。

## 分阶段运行和验收

- `python3 scripts/run_navsim_flowr2a.py check` 只运行预检。先检查两个 planner 各自的 12,146 个 token、历史 K0 均分和评分缓存，并在首个场景重算两条 K0。接着检查原始日志，分别读取 train、val、navtest 各一个样本并运行真实编码器。可选 `--native-check` 额外导入官方完整模型模块，对照官方 decoder 入口的数值，需要该模块的额外依赖。
- `python3 scripts/run_navsim_flowr2a.py run --train-only` 跳过 K0 预检及配对评测，仍构建三个划分的特征并完成训练。适用于还没定位旧轨迹归档的情况。
- `python3 scripts/run_navsim_flowr2a.py eval` 复用已完成的缓存和训练结果，执行两组配对评测。输出包含 K0、K20、相对 K0 的变化、相对旧 ChainFlow R2m K20 的变化和提升、持平、下降的场景数。
- `--gpus` 支持 1、2、4、8，默认 8。减少卡数会增加梯度累积以维持全局 batch 512。特征提取默认每卡 batch 16、每卡 4 个 I/O 线程，可在首次启动时用 `--batch-size`、`--io-threads` 调整。

DD 优先读取旧矩阵 `dd_transfer_sweep/R2m_dd_matrix/request.json` 或 `chainflow_score_b64_e40_sweep_dd_k20/request.json` 的 `base.dd_source`。同时支持从 `e2e_baselines` 和名称匹配的评测目录查找。首次通过后将文件路径和摘要记入 `evaluation/inputs.json`。

若未找到归档，在 `run` 或 `eval` 后添加 `--dd-starts` 和 `--trajdiff-starts` 指向各自的 JSONL 文件、含 `scenes.jsonl` 的目录或含 `part-*/scenes.jsonl` 的父目录。每行需有 `token`、`trajectories["0"]`（8 个以米和弧度表示的 x、y、yaw 三元组）及 `metrics["0"]["score"]`（0 到 1）。只有均分或 CSV 汇总时无法恢复原始轨迹。发现缺失、重复、评分不一致时停止，不会重新采样起点。

| Planner | 固定 K0 | 原 ChainFlow R2m K20 |
| --- | ---: | ---: |
| DiffusionDrive | 88.0337 | 89.1450 |
| TrajDiff | 88.6378 | 89.4017 |

表中均为[历史记录](https://github.com/ecowyk/Score_Function/blob/e8fd7c56ec6bcaedf394d7c414ae1db8d86fbfd6/docs/handoff/navsim_r2m/README.md)的 PDMS，单位为分。新结果见 `evaluation/summary.json`。评测在每个 token 上重新计算两条 K0，核对原始指标后再记录各自的 K20。两个 planner 共享同一个场景的特征，更新过程不访问评分函数。

## 实验定义

1. 从 FlowR2A 的 Stage 2 权重严格读取并冻结 `_backbone`、`_bev_downscale`、`_status_encoding` 和 `_keyval_embedding`。输入为当前帧左前、正前、右前三路图像，含当前帧的四帧 LiDAR 和四帧自车状态。取带位置编码的 64×256 BEV 特征和独立的 256 维 ego 投影。没有加载轨迹生成头、奖励预测头、VLM 或 DINO。论文应注明编码器来源和冻结方式，仍使用上游训练过的权重。
2. 仅用 85,109 个训练样本估计位置归一化统计量。验证集 18,179 个场景，navtest 12,146 个场景。特征只看当前和历史，未来 4 秒的 8 个专家轨迹点仅用作训练和验证目标。navtest 不构建未来轨迹标签。
3. 重新训练两个模态嵌入和原有的 `ScoreFunctionBranch`，共 1,917,444 个可训练参数。移除 16 个语义 token 和对应的 VLM 适配层，保留 64 个场景 token、1 个 ego token 以及独立 ego 条件。分支隐藏维度 192，6 头。DSM 只使用加噪专家轨迹，σ 为 0.1。训练中整条场景 token 以 0.10 概率置零，再对场景和 ego 特征加标准差 0.03 的高斯噪声。
4. [训练配置](../configs/navsim_flowr2a_b512_e100_R2m.json)沿用历史 R2m 的非 VLM 参数。默认 8 卡 × 32 × 累积 2，每轮 166 次更新，共 100 轮、16,600 次更新。前 664 步线性预热至 2e-4，完成第 70 轮后降至 2e-5。FP32、EMA 0.999、seed 20260922。每轮写入 `training/last.pt` 和 `training/history.json`。评测固定使用 `training/final_ema.pt`，γ 为 0.1，K 为 20。
5. 旧公开训练器仅含余弦调度。本分支依据运行记录重建 R2m 的条件增广和分段调度，无法保证与历史服务器工作树逐位一致。更换条件源还改变了输入模态与历史长度，不能把分数差单独归因于去掉 VLM。

## 本地测试

```bash
python3 -m pytest -q tests/test_flowr2a_*.py -rs
```

单元测试使用合成数据。真实权重、传感器文件、评测归档和多卡通信需要在目标节点验证。
