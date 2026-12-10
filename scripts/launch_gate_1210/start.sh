#!/usr/bin/env bash
set -euo pipefail
root=/home/data/wyk
out=$root/dataset/nuplan/exp/b4096_launch_gate_1210
dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$dir/../.." && pwd)
if [[ $# != 2 || $1 != --gpus ]]; then echo "Usage: bash $dir/start.sh --gpus 0,1,2,3" >&2; exit 2; fi
nvidia-smi
bash "$dir/verify.sh"
export NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-$root/nuplan-devkit}
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$root/dataset/nuplan}
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}
export NUPLAN_EXP_ROOT=$root/dataset/nuplan/exp
export PYTHONPATH="$repo:$repo/scripts:${FLOW_CODE:-$root/Flow-Planner}:$root/Diffusion-Planner:$NUPLAN_DEVKIT_ROOT:$root/tuplan_garage${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out/queue_logs"
log=$(mktemp "$out/queue_logs/queue_$(date +%Y%m%d_%H%M%S)_XXXXXXXX.log")
nohup "$root/envs/diffusion_planner/bin/python" -u "$dir/queue1210.py" --gpus "$2" >"$log" 2>&1 </dev/null &
printf 'Queue PID %s\nLog %s\nFollow: tail -f -- %q\n' "$!" "$log" "$log"
