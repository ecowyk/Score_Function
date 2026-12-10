#!/usr/bin/env bash
set -euo pipefail
root=/home/data/wyk
out=$root/dataset/nuplan/exp/friday_relay_1211
dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$dir/../.." && pwd)
if [[ $# -lt 2 || $1 != --gpus ]]; then
  echo "Usage: bash $dir/start.sh --gpus 0,1,2,3,4,5,6,7 [--no-wait] [--tasks b4096_wsd,b2048_wsd,deep4x256_full]" >&2
  exit 2
fi
py="$root/envs/diffusion_planner/bin/python"
export NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-$root/nuplan-devkit}
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$root/dataset/nuplan}
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}
export NUPLAN_EXP_ROOT=$root/dataset/nuplan/exp
export PYTHONPATH="$repo:$repo/scripts:$repo/scripts/launch_gate_1210:${FLOW_CODE:-$root/Flow-Planner}:$root/Diffusion-Planner:$NUPLAN_DEVKIT_ROOT:$root/tuplan_garage${PYTHONPATH:+:$PYTHONPATH}"

echo "=== Running 5-second CPU preflight check ==="
CUDA_VISIBLE_DEVICES="" "$py" "$dir/preflight.py" "$@"
(cd "$repo" && CUDA_VISIBLE_DEVICES="" "$root/envs/flow_planner/bin/python" -c 'from flow_score.planner import validate_final_epoch; from flow_planner.planner import FlowPlanner; import evaluate_flow_reactive_ramp')

mkdir -p "$out/logs"
log=$(mktemp "$out/logs/relay_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup "$py" -u "$dir/relay.py" "$@" >"$log" 2>&1 </dev/null &
pid=$!
sleep 2
if kill -0 "$pid" 2>/dev/null; then
  printf 'RELAY STARTED OK | PID=%s\nLOG=%s\nFollow: tail -f %s\nSummary: cat %s/SUMMARY.md\n' "$pid" "$log" "$log" "$out"
else
  echo "RELAY FAILED TO START! Log:" >&2
  cat "$log" >&2
  exit 1
fi
