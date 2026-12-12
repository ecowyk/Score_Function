#!/usr/bin/env bash
set -euo pipefail
root=/home/data/wyk
out="$root/dataset/nuplan/exp/b4096_wsd_multiseed_1212"
dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$dir/../.." && pwd)
py="$root/envs/diffusion_planner/bin/python"
export FLOW_CODE=${FLOW_CODE:-$root/Flow-Planner}
export DP_DIR=${DP_DIR:-$root/Diffusion-Planner}
export NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-$root/nuplan-devkit}
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$root/dataset/nuplan}
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}
export NUPLAN_EXP_ROOT="$root/dataset/nuplan/exp"
export PYTHONPATH="$repo:$repo/scripts:$repo/scripts/launch_gate_1210:$FLOW_CODE:$DP_DIR:$NUPLAN_DEVKIT_ROOT:$root/tuplan_garage"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# The controller is CPU only. Each fresh simulation gets the explicitly selected devices.
export CUDA_VISIBLE_DEVICES=""
cd "$repo"
for arg in "$@"; do
  case "$arg" in
    --check|-h|--help) exec "$py" -u "$dir/run.py" "$@" ;;
  esac
done
mkdir -p "$out/logs"
log=$(mktemp "$out/logs/queue_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup "$py" -u "$dir/run.py" "$@" >"$log" 2>&1 </dev/null &
pid=$!
printf 'PID=%s  LOG=%s\n' "$pid" "$log"
# Wait for real preflight success, rather than mistaking a live Python import for success.
while kill -0 "$pid" 2>/dev/null; do
  if grep -q '^\[READY\]' "$log"; then
    grep -E '^\[(CHECKED|READY)\]' "$log"
    printf 'Follow: tail -f %s\nSummary: cat %s/SUMMARY.md\n' "$log" "$out"
    exit 0
  fi
  sleep 2
done
rc=0
wait "$pid" || rc=$?
tail -60 "$log"
exit "$rc"
