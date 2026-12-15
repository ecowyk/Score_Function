#!/usr/bin/env bash
# Run from any directory. Use the existing nuPlan/DP environment on the node.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${GF_PYTHON:-/home/data/wyk/envs/diffusion_planner/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Set GF_PYTHON to the absolute path of your nuPlan Python executable: $python_bin not found." >&2
    exit 1
fi
export PYTHONNOUSERSITE=1
single=false
for arg in "$@"; do
    case "$arg" in
        --smoke|--full|--check-only|-h|--help) single=true ;;
    esac
done
if [[ "$single" == true ]]; then
    exec "$python_bin" -u "$here/launch.py" "$@"
fi
for arg in "$@"; do
    case "$arg" in
        --output|--output=*)
            echo "Use --output with --smoke or --full for a single named run." >&2
            exit 2 ;;
    esac
done
echo '[1/2] GameFormer raw E20 | one real scenario'
"$python_bin" -u "$here/launch.py" --smoke "$@"
echo '[2/2] Smoke verified | test14-hard NR, all 272 scenarios'
exec "$python_bin" -u "$here/launch.py" --full "$@"
