# NAVSIM · R2m 训练与跨 planner 评测（2026-12-02）

R2m 在冻结的 ChainFlow-VLA Stage2 条件上，用专家未来轨迹训练直接输出 score 的网络。评测时，每个 planner 提供自己的初始轨迹，同一场景沿用同一套 ChainFlow 条件和同一份 R2m 权重。下游主结果统一取第 100 轮 `final_ema.pt`，用 20 次 score 更新细化轨迹。训练配置、权重标识与分数来自项目负责人的运行记录。

## 九组配对结果

NAVSIM v1 navtest，PDMS 为 0–100 分，越高越好。K0 是该 planner 的原始轨迹，K20 从同一条轨迹开始。Δ 以分数点计，保留运行记录的四位小数。先对表中端点舍入再相减可能有 0.0001 分的差异。

| 初始轨迹来源 | K0 | K20 · R2m final | Δ PDMS |
| --- | ---: | ---: | ---: |
| DiffusionDrive | 88.0337 | 89.1450 | +1.1113 |
| TransFuser | 83.4045 | 88.1415 | +4.7370 |
| TrajDiff | 88.6378 | 89.4017 | +0.7639 |
| LTF | 84.1472 | 87.8142 | +3.6670 |
| DriveVLA-W0 | 87.0142 | 89.0031 | +1.9888 |
| ReCogDrive | 86.0240 | 88.2676 | +2.2436 |
| DRAMA（自训） | 80.9034 | 85.5300 | +4.6266 |
| AUGUSTUS-SFT | 90.5970 | 90.3115 | −0.2855 |
| SimWAM-IL | 90.3077 | 89.9918 | −0.3159 |

本批次九个起点中七个提升。两个 K0 超过 90 分的起点均小幅下降。两项观测尚不足以确定普遍的 90 分分界或下降的原因。DSM 训练仅使用专家轨迹及其加噪版本，损失中没有 PDMS 标签，refinement 也没有按 PDMS 排序或挑选候选轨迹。

### 为什么下游统一用 final EMA

DiffusionDrive（DD）在同一批 12,146 个 navtest 场景上配对，K0 为 88.0337。DD 矩阵的 K 为 0、5、10、15、20、30，主指标取 K20。推理步长参数 $\gamma=0.1$，训练噪声尺度 $\sigma=0.1$，评测 seed 为 20260922。

| 权重 | Epoch | 验证 DSM（EMA，越低越好） | DD K20 | Δ PDMS | 提升 / 下降 / 持平场景数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| best_ema.pt | 49 | 0.07997158 | 88.8460 | +0.8122 | 3890 / 4131 / 4125 |
| final_ema.pt | 100 | 0.09337009 | 89.1450 | +1.1113 | 3982 / 4161 / 4003 |

在同一个 DD 起点上，第 100 轮的验证 DSM 更高，K20 PDMS 却比第 49 轮高 0.2990 分。最低验证 DSM 和最高下游收益在这两个 checkpoint 上对应不同的权重。

## 模型、数据与训练

NAVSIM navtrain 划分为 85,109 个训练样本、18,179 个验证样本。目标为未来 4 秒的 8 个轨迹点，每点表示为归一化的 $(x,y,\cos\theta,\sin\theta)$。缓存位于本地 XFS，约 894 GB，共 13,876 个文件。每个缓存分片包含以下数组。

| 数组 | 形状、精度 | 内容 |
| --- | --- | --- |
| scene.npy | (N,64,256), fp16 | 64 个场景 token |
| ego.npy | (N,256), fp16 | 自车编码 |
| vlm.npy、offsets.npy | VLM 为 (ΣL,1536), fp16 | 拼接的变长 VLM token，offsets 定位各样本 |
| target.npy | (N,8,4), fp32 | 归一化专家未来轨迹 |

VLM token 经过 LayerNorm 和 1536→256 投影。16 个可学习 query 通过 8 头注意力提取语义 token。64 个 scene、1 个 ego、16 个语义 token 各加模态嵌入，再拼成 81 个条件 token。轨迹分支结合轨迹嵌入、时间位置编码、前置膨胀卷积（1、2）、对上述条件的交叉注意力、时序注意力及后置膨胀卷积（2、4），输出每个轨迹点的四维 score。ego 编码也单独传入轨迹分支。隐藏维度 192，轨迹注意力 6 头，dropout 0.1，仅预测 ego。

DSM 每个训练样本取一次 $\epsilon\sim\mathcal N(0,I)$。在归一化坐标中，$\tilde x=x+\sigma\epsilon$，损失为 $\operatorname{mean}[(\sigma s_\theta(\tilde x,c)+\epsilon)^2]$。四通道使用同一 $\sigma=0.1$，换回原始通道的噪声标准差依次为 0.864588522 m、0.218570890 m、0.1、0.1，最后两项是无量纲的方向分量。验证按场景固定生成噪声，seed 为 20260922，每个场景重复 4 次。

**条件增广 A** 仅在训练时启用。每个 scene token 独立以 0.10 的概率将整个 256 维向量置零，随后对 scene 加标准差 0.03 的高斯噪声。有效 VLM token 以 0.12 的概率被 mask，若全部丢弃则保留第一个有效 token。VLM 只使用 mask。ego 编码另加标准差 0.03 的高斯噪声。验证和 refine 使用完整条件。

**学习率与训练预算。** 全局 batch 512 = 8 卡 × 每卡 microbatch 32 × 梯度累积 2，drop_last，每轮 166 次参数更新，100 轮共 16,600 步。前 664 步从 2e-10 线性 warmup 至 2e-4，随后恒定，至 step 11,620（70 × 166）将学习率乘 0.1，余下 30 轮保持 2e-5。学习率乘数对应配置字段 `lr_gamma`，refinement 的步长参数对应 `gamma`。weight decay 为 1e-4，梯度裁剪为 5.0，EMA decay 为 0.999，训练精度为 FP32。逐项参数见[运行配置快照](navsim_chainflow_b512_e100_R2m.json)。

## 版本、文件与复现边界

服务器训练工作树报告的 HEAD 为 [b66340d](https://github.com/ecowyk/Score_Function/commit/b66340d4ecd78ccfc7b00606c31d3b13f682bd1e)。该提交的公开训练入口仅接受 cosine，R2m 使用的 token 增广、多阶段调度和 R2m 配置来自服务器运行版本。本目录的 JSON 保存了上报的训练参数。复现时需要同时取得支持这些参数的训练源码。

服务器 DD 评测工作树报告的 HEAD 为 [fea51c1](https://github.com/ecowyk/Score_Function/commit/fea51c1b442e63059c2d473710eb7b0328e65788)。公开提交包含 K20 评测入口。此次 DD 多 K 运行使用服务器工作树中的 `Score_Function_NAVSIM_ChainFlow_DDTransfer/scripts/eval_chainflow_score_on_dd_multi.py`；该文件未出现在上述提交中。

| 对象 | 运行记录中的标识 |
| --- | --- |
| ChainFlow-VLA Stage2 条件器 | SHA-256 `420bb9254d852234fbe59b7c14c1406157cdf5fde7a1b19bd78175f287748db5` |
| ChainFlow 源码 | commit `0f3565f66546139a0183bc5807d5f7234ae2d4b0` |
| DINOv2 骨干 | `vit_small_patch14_reg4_dinov2.lvd142m`，SHA-256 `dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d` |
| 条件缓存 | cache_fingerprint `e368b246ad46eb8bb3003711cf20dd9cca82e34a1249e4cc20eedc5b8d2ee878` |
| R2m run.json | signature `c6129e3c6881844ee367f51b307cbfa4d881b5db1747933f54f0c054ceb50237` |
| best_ema.pt | SHA-256 `949c4042d26759bd0561902fcb4963994735ca8c0dcc67c9e264c486e3999610` |
| final_ema.pt | SHA-256 `e905f839b77718774bc81fb771ea55da9a40df9e3640924101ea081963b7f443` |

下面记录服务器已有工作树的启动命令。环境为 Python 3.9、PyTorch 2.5.1+cu124。数据、权重、运行回执和服务器源码补丁由实验服务器保存，此次归档未重新运行训练或从逐场景结果重算 PDMS。

```bash
SCORE_ROOT=/home/data/wyk
SCORE_REPO="$SCORE_ROOT/Score_Function_NAVSIM_ChainFlow_B64_E40"
NAVSIM_EXP="$SCORE_ROOT/dataset/navsim/exp"
cd "$SCORE_REPO"
export PYTHONPATH="$SCORE_REPO:$SCORE_REPO/score_function${PYTHONPATH:+:$PYTHONPATH}"
export CF_CUDA_MEMORY_GB=12 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NCCL_IB_DISABLE=1
nice -n 19 "$SCORE_ROOT/envs/chainflow/bin/python" -m torch.distributed.run \
  --standalone --nproc_per_node=8 -m score_function.navsim_chainflow.train \
  --cache-dir /cache/chainflow_score_cache_v1 \
  --output "$NAVSIM_EXP/chainflow_score_b512_e100_R2m" \
  --config "$SCORE_REPO/configs/navsim_chainflow_b512_e100_R2m.json" \
  --microbatch-size 32 --workers 2
```

DD 原始矩阵是 `$NAVSIM_EXP/chainflow_score_b64_e40_sweep_dd_k20/request.json`。R2m 矩阵是 `$NAVSIM_EXP/dd_transfer_sweep/R2m_dd_matrix/request.json`，其中两份权重的键为 `r2m/best` 和 `r2m/final`。

## 消融命名

| 组 | 相对改动 |
| --- | --- |
| R1 | b512-e100，warmup + cosine，无条件增广 |
| R2 | R1 + 条件增广 A |
| R2m | R2 仅将 cosine 换为 MultiStep，milestone 70，学习率乘 0.1 |
| R3 / R3m | R1 + D1，归一化四通道噪声标准差依次为 [0.057831, 0.228759, 0.02, 0.02] |
| R4 / R4m | R2 + D1，每样本 2 次噪声采样，EMA decay 改为 0.9995 |
| R5 / R5m | R4 再将 dropout 改为 0.2，将语义 token 数改为 8 |

带 m 的组统一使用上述 MultiStep 调度。项目负责人另报告，采用 D1 的相关配置在 DD 上相对 K0 的 Δ 约为 −2.7 至 −2.1 分。此处保留范围，各组精确分数需对应的运行结果。
