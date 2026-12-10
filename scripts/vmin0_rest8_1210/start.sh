#!/usr/bin/env bash
set -euo pipefail
root=/home/data/wyk
out=$root/dataset/nuplan/exp/b4096_vmin0_rest8_1210
dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$dir/../.." && pwd)
if [[ $# != 2 || $1 != --gpus ]]; then
  echo "Usage: bash $dir/start.sh --gpus 0,1,2,3,4,5,6,7" >&2
  exit 2
fi
nvidia-smi
export NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-$root/nuplan-devkit}
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$root/dataset/nuplan}
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}
export NUPLAN_EXP_ROOT=$root/dataset/nuplan/exp
export PYTHONPATH="$repo:$repo/scripts:$repo/scripts/launch_gate_1210:${FLOW_CODE:-$root/Flow-Planner}:$root/Diffusion-Planner:$NUPLAN_DEVKIT_ROOT:$root/tuplan_garage${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out/queue_logs"
log="$out/queue_logs/queue_$(date +%Y%m%d_%H%M%S).log"
nohup "$root/envs/diffusion_planner/bin/python" -u "$dir/queue_vmin0.py" --gpus "$2" >"$log" 2>&1 </dev/null &
pid=$!
sleep 2
if kill -0 "$pid" 2>/dev/null; then
  printf 'STARTED OK | PID=%s\nLOG=%s\nFollow: tail -f %s\nSummary: cat %s/SUMMARY.md\n' "$pid" "$log" "$log" "$out"
else
  echo "FAILED TO START! Last log lines:" >&2
  cat "$log" >&2
  exit 1
fi
