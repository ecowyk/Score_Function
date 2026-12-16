#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline RAY_USAGE_STATS_ENABLED=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK MASTER_ADDR MASTER_PORT RAY_ADDRESS
export PYTHONPATH="$(cd "$here/../.." && pwd)"
for opt in "$@"; do
  case "$opt" in
    --status|--watch|-h|--help) exec python3 -u "$here/../flowdrive_matrix/fd_k20.py" "$@" ;;
  esac
done
py="${DSM_PYTHON:-/home/data/wyk/envs/diffusion_planner/bin/python}"
[[ -x "$py" ]] || { echo "Set DSM_PYTHON to the training interpreter. Missing $py" >&2; exit 2; }
exec "$py" -u "$here/../flowdrive_matrix/fd_k20.py" "$@"
