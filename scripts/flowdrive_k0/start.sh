#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${FD_PYTHON:-/home/data/wyk/envs/diffusion_planner/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Missing $python_bin. Set FD_PYTHON to the absolute path of the nuPlan Python interpreter." >&2
    exit 1
fi
export PYTHONNOUSERSITE=1
exec "$python_bin" -u "$here/launch.py" "$@"
