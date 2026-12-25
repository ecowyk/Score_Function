# 实验结果、协议和解释边界

## 2026-12-26 补录

[最新成绩、统计和分批索引](results_20261226/README.md)收录 DP 六格、FlowDrive 4s 已取得的四格多 seed 数据、NAVSIM 两套编码器的九组配对，以及 SimWAM-IL 和 AUGUSTUS-SFT 各五个采样 seed。来源与精度见 [SOURCES.md](SOURCES.md)。[EXPERIMENTS.csv](EXPERIMENTS.csv) 新增 177 行分数，按 `D26_` 前缀筛选。每行是单项得分，配对增益请读原始宽表的 Δ 列。

[历史台账](results_20261226/historical/README.md)另存早期 σ、K、γ、门控、不同规划器、Toy 与其他诊断。旧表中的跨 seed 拼接、近似值和待核实项不加入多 seed 汇总。

## 2026-11-02 历史索引

整理日期：2026-11-02。下表是**历史报告的结果索引**，不是本次从服务器重新核算的最终论文表。所有得分均为0–100分制；“提升”是分数点差值。原始路径、seed或权重未取得时保留未知，不猜填。

NAVSIM 的九组配对结果和 DD 的 best/final 对照见 [R2m navtest 实验（2026-12-02）](navsim_r2m/README.md)。

## 已报告的主要结果

| 条件 | Baseline / 配置 | K0 | refine | 差值 | 备注 |
| --- | --- | ---: | ---: | ---: | --- |
| test14-hard NR | DP → S10-G K20 | 75.5216 | 77.1190 | +1.5974 | 固定sigma比较批次；不与其它seed的K0交叉配对 |
| test14-hard NR | DP → S05-G K20 | 75.5216 | 76.9929 | +1.4713 | sigma=0.05，529 epoch |
| test14-hard NR | DP → S05-G_plus100 K20 | 75.5216 | 76.7071 | +1.1855 | sigma=0.05，629 epoch |
| test14-hard NR | UrbanDriver → S10-G K20 | 43.8898 | 57.0641 | +13.1743 | 原始回执待补 |
| test14-hard NR | PlanTF epoch17 → S10-G K20 | 66.3397 | 76.2156 | +9.8759 | 与epoch24分别报告 |
| test14-hard NR | PlanTF epoch24 → S10-G K20 | 69.4599 | 77.5052 | +8.0453 | 原始回执待补 |
| test14-hard NR | PDM-Open → S10-G K20 | 33.5111 | 49.6967 | +16.1856 | 原始回执待补 |
| test14-hard NR | GC-PGP → S10-G K20 | 46.7213 | 43.4881 | -3.2332 | 明确的负结果，原因尚未确定 |
| test14-hard NR | PLUTO w/o refine → S10-G K20 | 73.6199 | 76.9245 | +3.3046 | 历史配对计数：改善102，变差104，相同66 |
| test14-hard R | DP → S10-G K20 | 68.9747 | 68.6230 | -0.3517 | 不应写成R集稳定提升 |
| test14-random R | DP → S10-G K20 | 82.9723 | 83.4659 | +0.4936 | 小幅改善，需完整配对证据 |
| test14-hard NR | Flow，旧CFG=1.0 | 72.8647 | 未收录 | — | 272/272；文档给出的论文参考76.47不能当本地基线 |

这里的 PLUTO 是 **w/o refine** 版本，不能省略这个限定。八个评测配置包含 PlanTF 两个checkpoint，不等于八个独立方法家族。不同 baseline 的adapter还可能带来条件计算成本，不能只比较分数而声称相同延迟。

机器可读的同一记录见 [EXPERIMENTS.csv](EXPERIMENTS.csv)。`evidence_level=user_reported` 表示来自历史讨论/输出，`source_id`可在[SOURCES.md](SOURCES.md)查到范围。未取得元数据的单元格为空；CSV中的完成状态也是报告时状态。

## DP 多 seed 与 K

已讨论过 seed=20260920–20260924，K=0/5/10/20/50/100 的矩阵。hard-NR记录支持K20是较稳定的后续主设置，但本次没有取回完整精确的hard矩阵，因此不在这里重新生成均值、标准差、置信区间或“每个seed都最优”的断言。

2026-10-14 用户贴出的 random-NR 矩阵已逐值保存在 [DP_RANDOM_NR_20261014.csv](DP_RANDOM_NR_20261014.csv)。其中K100为failed/pending，是**当时**的状态。K20在这五个已报告seed上均高于各自K0；但例如seed20260921的K50=90.8115高于其K20=90.1995，足以说明K20并非逐项最优。

不要把一个seed的最高K20与另一个seed的最低K0相减来报告方法收益。应按seed配对，再汇总均值和变异。失败项保持失败/缺失状态，不计为0或自动排除后当作完整矩阵。

## Energy 与较早负结果

S05-L、邻车条件等早期结构/预算设置曾有负收益记录，但不能将它们等同于训练对齐后的S10-G。Energy也经历了早期不充分对齐到后期E10-G的变化。

已知E10-G训练完成；历史检索中K0参考为75.3152，但尚未拿到同一评测目录的K5/10/20原始数值，因此不在主结果CSV中拼接。以 `E10_G_aligned_1025_v1/evaluation/energy_vs_direct.csv` 为补录入口。K50/100曾被停止，不能自动认定已完成。

## 公平比较所需字段

一条可用于正式比较的结果应能追溯：数据划分及版本、NR/R、完整(log,scenario token)集合、baseline/score的checkpoint与hash、代码commit/dirty patch或冻结源码hash、归一化与条件encoder、推理seed及RNG策略、K/gamma/sigma、Flow CFG、控制器/仿真/指标配置、成功场景数、原始结果路径和逐场景分数。

同seed只约束随机策略，不保证K0和K20整段闭环的初始planner轨迹完全一致：refinement影响ego执行后，后续观测和条件已分叉。离线固定同一帧候选轨迹的比较才是严格的同起点诊断。

Flow的每场景seed策略与调度无关，并在score载入/更新时保存原生RNG；这是本项目明确采用的配对策略，不等于作者官方评测策略。Flow原生4步midpoint和score K20是两个独立参数。

## 值得继续分析的现象

- PLUTO平均分提高但改善场景数少于变差场景数：需要比较幅度、严重失败和场景分布，不能只计胜负。
- GC-PGP下降：先审计坐标/时域/heading转换与原生K0一致性，再讨论score分布外输入或固定K的适应性。
- hard-R未改善：历史讨论涉及IDM周车初始投影及历史状态不连续。它是待核实的仿真机制/归因问题，不能写成已经证明的score失效原因，也不应直接把周车机制套到ego。
- 更大K可能减弱收益：不能用“推得更久”替代闭环验证，也不能用ADE的最小点直接定义条件密度峰。
- Flow与官方数值差异尚未完全解释：CFG版本、噪声构造、seed策略和完整协议均要分开记录，不能挑test设置追分后当作原版复现。
