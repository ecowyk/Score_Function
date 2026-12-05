#!/usr/bin/env bash
# Run Flow Planner + frozen S10-G K20 with near-horizon temporal ramp.
# Unlike sim_flow_score_queue.sh, CODE_ROOT MUST precede any legacy code in PYTHONPATH
# so Python imports the updated refinement.py with near_horizon_ramp_steps support.
set -euo pipefail

CODE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export UD_ROOT=${UD_ROOT:-/home/data/wyk}
export FLOW_CODE=${FLOW_CODE:-$UD_ROOT/Flow-Planner}
export FLOW_CHECKPOINT=${FLOW_CHECKPOINT:-$FLOW_CODE/checkpoints/model.pth}
export FLOW_CONFIG=${FLOW_CONFIG:-$FLOW_CODE/checkpoints/model_config.yaml}
export NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-$UD_ROOT/nuplan-devkit}
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$UD_ROOT/dataset/nuplan}
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}
export NUPLAN_EXP_ROOT=${NUPLAN_EXP_ROOT:-$NUPLAN_DATA_ROOT/exp}
export SCORE_CONFIG=${SCORE_CONFIG:-$NUPLAN_EXP_ROOT/score_G_transfer_1014_v1/models/S10-G/config.json}
export SCORE_CHECKPOINT=${SCORE_CHECKPOINT:-$NUPLAN_EXP_ROOT/score_G_transfer_1014_v1/models/S10-G/final_ema.pt}
PYTHON=${PYTHON:-$UD_ROOT/envs/flow_planner/bin/python}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HYDRA_FULL_ERROR=1 NODE_RANK=0 NUM_NODES=1
export PYTHONPATH="$CODE_ROOT:$FLOW_CODE:$UD_ROOT/Diffusion-Planner:$NUPLAN_DEVKIT_ROOT:$UD_ROOT/tuplan_garage"
unset NUPLAN_HYDRA_CONFIG_PATH RAY_ADDRESS

cd "$FLOW_CODE"
test -s "$FLOW_CHECKPOINT"
test -s "$FLOW_CONFIG"
test -s "$SCORE_CONFIG"
test -s "$SCORE_CHECKPOINT"

exec "$PYTHON" -u "$CODE_ROOT/scripts/evaluate_flow_reactive_ramp.py" "$@"
