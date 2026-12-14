# nuPlan 零训练消融 · B4096-WSD 门控与 DP 原生解码器

基于 `7047e86`，实验约束见[方法文档第 1、2、4 节](method_rationale_standalone_marginal_score.md)。使用独立 clone。只在评测节点运行，不调用训练、导出、切换或停止旧队列的入口。

## 启动与续跑

在新 clone 根目录运行。默认 `all` 自动预检后串行执行两套实验，先扫描 24 格，再做 7 次 DP 闭环。中断后重复启动命令。启动脚本会打印后台 PID 和日志路径，看到 `[WAIT]` 或 `[READY]` 后可以离开终端。

```bash
bash scripts/ablation_1214/start.sh all --gpus 0,1,2,3,4,5,6,7
```

以下命令按需单独使用。默认等待五种子队列的 `b4096_wsd_multiseed_1212/status.json` 同时满足 `state=complete` 和 `pairs=60`，每 60 秒读一次。状态缺失或未完成时继续等待。确认节点资源可用后，可加 `--no-wait` 跳过这项等待。仍会检查设备编号、CUDA 可见性、输入、配对和新队列锁。脚本不抢占 GPU，也不强制独占。两个入口单独并发启动时应自行划分 GPU。

```bash
# 只做 CPU 预检，包括已完成结果复核，不获取队列锁，不新建结果文件
bash scripts/ablation_1214/start.sh all --check-only

# 单独启动扫描或单独跑与主表对齐的四组 DP 对照
bash scripts/ablation_1214/start.sh sweep --vmins 0.0,3.0
bash scripts/ablation_1214/start.sh native --min-speed-mps 1.5

# 后续追加 2.0，保留已验证的其他列
bash scripts/ablation_1214/start.sh sweep --vmins 2.0 --no-wait
```

使用已有 `/home/data/wyk/envs/{diffusion_planner,flow_planner}/bin/python`、两套官方代码和 nuPlan。预检读取 Friday 已发布的 `inputs.json`、对应 K0 与 `eval/b4096_wsd/<key>/done.json` 和原始 Hydra、runner、聚合文件。不会生成或修复历史清单。校验 WSD 的配置、权重、冻结 DP 身份和历史评测指纹。分数文件只取指定运行目录中唯一的官方聚合，排除含 `smoke` 的路径。历史清单里的 `all` 是较早的 B4096，扫描使用 Friday 的 WSD E150 作为 1.5 对照。

## 文件与进度

两套实验在 `/home/data/wyk/dataset/nuplan/exp/` 下独立保存。各有 `queue.lock`、`protocol.json`、`status.json`、`SUMMARY.md` 和 `SUMMARY.json`。`all` 的总日志在扫描目录的 `logs/`，单独启动的日志在各自的 `logs/`。

```bash
exp=/home/data/wyk/dataset/nuplan/exp
for q in b4096_wsd_vmin_sweep_1214 dp_native_score_ablation_1214; do
  cat "$exp/$q/status.json" "$exp/$q/SUMMARY.md"
done
```

单个任务位于 `cells/<vmin_数值或base>/<key>/<variant>/`。每次尝试写入全新的 `attempt_<uuid>/simulation/`，包含 `console.log`、`frames/` 和官方评测产物。每格核验成功后原子写入 `done.json` 并立即更新两份汇总。续跑会复核协议、配置、场景、官方分数、配对和逐帧审计。无凭据的未完成尝试原样保留，重跑该格。已有凭据但复核失败会停止并给出错误，避免混合不同版本的数据。已成功的格不重跑。一个任务失败时，同一启动命令中的后续任务暂停。

## 任务 1 · 门控扫描

固定权重为 `/home/data/wyk/outputs/score_aligned_1004/S10_G_b4096_wsd_20261211/runs/S10-G-b4096-wsd/score/final_ema.pt`，E150、step 34650。两套实验均固定推理 seed 20260922、K20、γ=0.1、σ=0.1、自车航向投影、H=10、门控模式 all，禁用进度投影和时间权重渐变。Flow CFG=1.8。输入初始规划前 10 个点对应的 1 秒平均规划速度严格小于阈值时跳过全部精修，0.0 关闭门控。DP 沿用原时间戳 seed 和仿真配置。Flow 在每个场景初始化前重置原生随机流。

每个阈值都按下表从左到右执行。先完成 0.0 全部 12 格，再进行 3.0。1.5 只读取历史结果。

| 阶段 | 顺序 |
| --- | --- |
| test14，8 格 | flow_random_NR → dp_random_NR → dp_hard_R → flow_hard_R → flow_random_R → flow_hard_NR → dp_hard_NR → dp_random_R |
| val14，4 格 | dp_val_NR → flow_val_NR → dp_val_R → flow_val_R |

跳过率按跳过的规划调用数除以全部已审计调用数。新跑的 DP 直接读取实际精修 trace，Flow 依据原 K20 路径仅在门控时原样返回 native 轨迹对象的行为记录，并与首帧审计交叉检查。每个场景结束时与 nuPlan 报告的调用次数核对。历史 1.5 的 Flow 只报告每场景首帧，DP 当时关闭 trace，标为无记录。两个口径不可直接比较。

总分取官方 `final_score × 100`，报告相对 K0 和 1.5 的差值。两套报告都按相同的 `(log_name, scenario_token)` 配对，子指标为逐场景差值均值乘 100，涵盖无自车责任碰撞 NC、可行驶区域 DAC、是否推进 Prog、TTC、舒适度 Comfort 和沿专家路线进度 Route。新增归零与救回按场景总分跨过零分容差的方向分别统计，容差为百分制 10⁻⁶ 分。仅发布完整成功的配对。

## 任务 2 · DP test14-hard NR，272 场景

默认 `--min-speed-mps 1.5,0.0`。单独重新执行一次无门控 K0，两种阈值各执行固定周车、联合更新、Ours B4096-WSD 三组。重新执行 K0 和 Ours 用于共同初始化及位移核验，四组每个阈值共享同一份 K0 分数。各阈值下每次规划仅调用一次官方采样器，四个候选共享该帧观测、编码、初始联合预测及有效周车 mask，只有选中组的自车轨迹交给控制器。K0 原样执行官方轨迹，附加候选只用于核验。计算额外候选会增加耗时，不能将这个运行时间当作单一方法的推理延迟。

- 预检实例化冻结 DP，以双精度调用实际 `decoder.sde.marginal_prob(ones, t)`，检查有效噪声单调和根的区间，用二分求解 σₜ/αₜ=0.1，残差须小于 10⁻⁶。正常启动把 `t0`、`alpha_t0`、`sigma_t0`、`sigma_tilde` 写入协议，仿真时重新核对。只接受 `x_start`。
- 官方 DiT 每个 actor 的第 0 个 token 是当前观测，保持不变。仅将归一化后的 80 个未来点乘 αₜ，每步使用固定 t₀。每个更新变量使用同一次解码得到的干净预测，按 `0.9 z + 0.1 x̂₀` 更新。每步只投影自车航向。
- `dp_native_frozen_nbr` 始终固定有效周车初值。`dp_native_joint` 同步更新有效周车，填充项保持屏蔽，最终丢弃周车更新。两种原生更新在有效帧首步的自车归一化轨迹最大绝对差必须 ≤10⁻⁶。Ours 继续使用现有独立自车 Score。
- 每帧记录初始联合预测及 mask 的 SHA-256，跨组核对 272 个场景的首帧时间戳与两项哈希的多重集。闭环动作不同会改变后续观测，不能要求不同闭环执行后的场景状态保持相同。同一观测内始终用同一份采样做四组计算。
- 自车与周车 XY 位移均为最终相对初始的 80 个未来点平均欧氏距离，单位米。自车按规划帧平均，周车在丢弃前按有效车辆与帧的组合平均，跳过帧贡献零，无有效周车记为缺失。这项诊断可量化周车轨迹的改动，不能单凭位移断言计算浪费或安全性。四组差异还涉及训练目标、调度和架构，结论限于组合效果。

## CPU 验证

在测试环境准备 Torch、pytest、Hydra、pandas、PyArrow 及官方项目的依赖。以下命令启用真实官方接口测试，测试只用合成输入与合成权重。未设置官方代码路径时相应集成测试会跳过。

```bash
export SCORE_FUNCTION_OFFICIAL_ROOT=/home/data/wyk/Diffusion-Planner
export PYTHONPATH="$PWD:$PWD/tests:$PWD/scripts:$SCORE_FUNCTION_OFFICIAL_ROOT:/home/data/wyk/Flow-Planner:/home/data/wyk/nuplan-devkit:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m pytest -q -rs tests/test_ablation1214*.py
```

测试覆盖真实 SDE、官方采样与解码、K0 轨迹逐点一致、首步检查、有效与填充周车、门控、逐帧回调、命令预检、模拟完整队列、错误配对拒绝、失败重启与报告。真实闭环分数应从服务器核验后的 `SUMMARY.json` 读取。
