# GameFormer w/o refine. · nuPlan test14-hard NR

仅运行第三方 E20 的单轨迹规划头。目标是对照 [Diffusion Planner 表 1、附录 C.4](https://arxiv.org/pdf/2501.15564) 的 **7.08 / 100**。论文作者自行训练了 GameFormer，此处使用的 [第三方权重](https://github.com/ztony0712/GameFormer-Planner-Reproduction/blob/459ceb3f95df945da496be4618982486cd3a42b0/training_log/model/model_epoch_20_valADE_1.4867.pth) 未公布完整训练场景清单。输出给出实测值与论文值的有符号分差，不预设成功阈值。

## 服务器启动

在本分支仓库根目录执行。选择空闲 GPU，示例使用 8 张卡。脚本在前台运行，建议使用 tmux，也可使用下方的后台命令。

```bash
bash scripts/gameformer_raw_k0/start.sh --gpus 0,1,2,3,4,5,6,7
```

默认先用列表中第一张卡完成一个真实场景，验证成功后运行全部 272 个场景。两次评测使用独立的新目录，首个场景会在正式评测中重新执行。任一阶段失败都会停止。完整评测使用 Ray，单次仿真申请 1 GPU 和 2 CPU，种子 20260922。脚本不调度其他实验。

如需在后台启动，下面的命令与上方命令任选一个。

```bash
log="gameformer_raw_$(date +%Y%m%d_%H%M%S).log"
nohup bash scripts/gameformer_raw_k0/start.sh --gpus 0,1,2,3,4,5,6,7 > "$log" 2>&1 < /dev/null &
echo "PID=$! LOG=$log"
tail -f "$log"
```

### 分步执行

```bash
# 下载或校验权重，在 CPU 严格加载并组装评测配置，无仿真
bash scripts/gameformer_raw_k0/start.sh --check-only
# 仅单场景
bash scripts/gameformer_raw_k0/start.sh --smoke --gpus 0
# 已验证单场景后，可直接运行整组
bash scripts/gameformer_raw_k0/start.sh --full --gpus 0,1,2,3,4,5,6,7
```

首次启动会下载指定版本到 `/home/data/wyk/checkpoints/gameformer/model_epoch_20_valADE_1.4867.pth`。已有文件只校验，不覆盖。若服务器无法访问 GitHub，可在可联网的机器上下载[原始文件](https://raw.githubusercontent.com/ztony0712/GameFormer-Planner-Reproduction/459ceb3f95df945da496be4618982486cd3a42b0/training_log/model/model_epoch_20_valADE_1.4867.pth)，放到上述路径，或在启动命令追加 `--checkpoint /path/to/model_epoch_20_valADE_1.4867.pth`。检查文件大小 40,059,728 字节和 Git blob `244ee76065745fc475317f0e56dc20e562da7b4e`，使用 `weights_only=True` 和 `strict=True` 加载。

### 环境与场景

复用现有 nuPlan 环境，无需安装规则优化器。各项可用同名环境变量覆盖。

| 变量 | 默认路径 |
|---|---|
| GF_PYTHON | `/home/data/wyk/envs/diffusion_planner/bin/python` |
| NUPLAN_DEVKIT_ROOT | `/home/data/wyk/nuplan-devkit` |
| NUPLAN_DATA_ROOT | `/home/data/wyk/dataset/nuplan` |
| NUPLAN_MAPS_ROOT | `$NUPLAN_DATA_ROOT/maps` |
| NUPLAN_EXP_ROOT | `$NUPLAN_DATA_ROOT/exp` |
| DP_CODE | `/home/data/wyk/Diffusion-Planner` |

读取 `$DP_CODE/diffusion_planner/config/scenario_filter/test14-hard.yaml`，也可传 `--split /path/to/test14-hard.yaml`。校验 [DP 官方 272 个 token](https://github.com/ZhengYinan-AIR/Diffusion-Planner/blob/a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df/diffusion_planner/config/scenario_filter/test14-hard.yaml) 的集合指纹。数据目录支持 `nuplan-v1.1/test` 和 `nuplan-v1.1/splits/test`。

若 `$NUPLAN_EXP_ROOT/friday_relay_1211/inputs.json` 中 `dp_hard_NR.k0` 对应结果可用，就读取其场景对并核对仿真配置。可用 `--reference` 指向已完成的 DP hard NR 运行目录。缺少历史结果时使用官方 token，并交叉验证本次 runner 和聚合文件中的日志名及场景标识。此过程不加载 DP 权重。

## 评测路径与产物

[官方 GameFormer-Planner c6f3a69](https://github.com/MCZhi/GameFormer-Planner/tree/c6f3a69b947edd0c3079e458275fc490520e8bde) 的模型、模块、观测适配器原样放入 `vendor/`，许可证见 [vendor/LICENSE](vendor/LICENSE)。保留导航路线、3 层编码器、2 级交互、10 个预测邻车、6 个模态及神经规划头的动力学积分。只取第二项输出 `ego_plan[0]`，直接交给 nuPlan 的 `transform_predictions_to_states`。无参考线搜索、投影、规则优化、Score 或 MDI。

每个运行目录由终端中的 `RUN_DIR=` 标出，默认位于 `$NUPLAN_EXP_ROOT/gameformer_raw/closed_loop_nonreactive_agents/test14-hard/`。各目录保留 `console.log`、`protocol.json`、`expected.json`、`audit/` 和官方结果。若 Ray 反序列化导致历史缓冲区变长，保留最近 22 帧供原生适配器去掉首帧。首帧检查实际输入 21 帧、未来 80 个点和含当前状态的 81 个时间戳。

通过场景集合、成功状态、首帧记录和聚合核对后写入 `result.json`，终端打印 `RESULT=`。完整结果中的 `score` 是官方 final_score × 100，`delta_vs_paper` 是实测分数减 7.08。另含八个子指标和零分场景计数。单场景不计算论文差值。若仅需重读现有结果，使用对应目录的实际路径。

```bash
run=/path/to/full_run
/home/data/wyk/envs/diffusion_planner/bin/python scripts/gameformer_raw_k0/report.py \
    --run-dir "$run" --expected "$run/expected.json"
```
