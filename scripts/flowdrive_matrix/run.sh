#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline RAY_USAGE_STATS_ENABLED=0
if [[ "${1:-}" == --status ]]; then
    shift
    exec python3 -u "$here/fd_status.py" "$@"
fi
python_bin="${FD_PYTHON:-/home/data/wyk/envs/diffusion_planner/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Set FD_PYTHON to the nuPlan/DP interpreter path. Missing $python_bin" >&2
    exit 2
fi
exec "$python_bin" -u "$here/fd_matrix.py" "$@"
