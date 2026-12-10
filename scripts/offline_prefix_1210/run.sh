#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$dir/../.." && pwd)
root=/home/data/wyk
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$root/dataset/nuplan}
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}
export NUPLAN_EXP_ROOT=$root/dataset/nuplan/exp
export PYTHONPATH="$repo:$repo/scripts:${FLOW_CODE:-$root/Flow-Planner}:${DP_DIR:-$root/Diffusion-Planner}:${NUPLAN_DEVKIT_ROOT:-$root/nuplan-devkit}:$root/tuplan_garage${PYTHONPATH:+:$PYTHONPATH}"
exec "$root/envs/flow_planner/bin/python" -u "$dir/check.py" "$@"
