#!/usr/bin/env bash
# Read-only preflight or detached evaluation, with no dependency on a training shell.
set -euo pipefail
root=/home/data/wyk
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
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 CUDA_VISIBLE_DEVICES=""
unset RAY_ADDRESS NUPLAN_HYDRA_CONFIG_PATH
cd "$repo"
cmd=("$py" -u -m scripts.ablation_1214.run)
case "${1:-}" in
  sweep|all) out="$NUPLAN_EXP_ROOT/b4096_wsd_vmin_sweep_1214" ;;
  native) out="$NUPLAN_EXP_ROOT/dp_native_score_ablation_1214" ;;
  -h|--help) exec "${cmd[@]}" --help ;;
  *) echo "Usage: bash $dir/start.sh {sweep|native|all} [--check-only] [--no-wait] [--gpus 0,1,...]" >&2; exit 2 ;;
esac
for arg in "$@"; do
  case "$arg" in
    --check-only|-h|--help) exec "${cmd[@]}" "$@" ;;
  esac
done
[[ ! -L "$out" && ! -L "$out/logs" ]] || { echo "Refusing linked output" >&2; exit 1; }
mkdir -p "$out/logs"
log=$(mktemp "$out/logs/${1}_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup "${cmd[@]}" "$@" >"$log" 2>&1 </dev/null &
pid=$!
printf 'PID=%s  LOG=%s\n' "$pid" "$log"
# Wait until both preflight and the startup decision have completed.
while kill -0 "$pid" 2>/dev/null; do
  if grep -Eq '^\[(WAIT|READY)\]' "$log"; then
    grep -E '^\[(CHECKED|WAIT|READY|CPU)\]' "$log"
    printf 'Follow: tail -f %s\n' "$log"
    exit 0
  fi
  sleep 2
done
rc=0
wait "$pid" || rc=$?
tail -60 "$log"
exit "$rc"
