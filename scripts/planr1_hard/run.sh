#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=20260922
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline RAY_USAGE_STATS_ENABLED=0
for flag in "$@"; do
    case "$flag" in
        --help|-h|--status|--watch) exec python3 -u "$here/r1_run.py" "$@" ;;
    esac
done
py="${R1_PYTHON:-/home/data/wyk/envs/diffusion_planner/bin/python}"
if [[ ! -x "$py" ]]; then
    echo "Set R1_PYTHON to your nuPlan + DP interpreter. Missing $py" >&2
    exit 2
fi
exec "$py" -u "$here/r1_run.py" "$@"
