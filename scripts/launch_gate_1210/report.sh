#!/usr/bin/env bash
set -euo pipefail
root=/home/data/wyk
out=$root/dataset/nuplan/exp/b4096_launch_gate_1210
dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$dir/../.." && pwd)
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$repo:$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
exec "$root/envs/diffusion_planner/bin/python" -u "$dir/summary1210.py" --out "$out" --repo "$repo"
