#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
code="$(cd "$here/../.." && pwd)"
cd "$code"
export PYTHONPATH="$code:$here:$code/scripts/flowdrive_matrix"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline RAY_USAGE_STATS_ENABLED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK MASTER_ADDR MASTER_PORT RAY_ADDRESS
for flag in "$@"; do
    case "$flag" in
        --status|--watch|--help|-h) exec python3 -u "$here/seed_queue.py" "$@" ;;
    esac
done
python="${DSM_PYTHON:-/home/data/wyk/envs/diffusion_planner/bin/python}"
[[ -x "$python" ]] || { echo "Missing $python. Set DSM_PYTHON to the original interpreter." >&2; exit 2; }
if [[ -f "$here/SHA256SUMS" ]]; then
    (cd "$here" && sha256sum --quiet --check SHA256SUMS)
fi
exec "$python" -u "$here/seed_queue.py" "$@"
