#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$dir/../.." && pwd)
root=/home/data/wyk
out=$root/dataset/nuplan/exp/b4096_launch_gate_1210
mkdir -p "$out/tooling"
exec 9>"$out/tooling/test.lock"
flock -n 9 || { echo "Another test run is active"; exit 1; }
cd "$repo"
head=$(git rev-parse HEAD)
echo "Testing $head in $repo"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-$root/nuplan-devkit}
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$root/dataset/nuplan}
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}
export NUPLAN_EXP_ROOT=${NUPLAN_EXP_ROOT:-$NUPLAN_DATA_ROOT/exp}
export PYTHONPATH="$repo:$repo/scripts:${FLOW_CODE:-$root/Flow-Planner}:$root/Diffusion-Planner:$NUPLAN_DEVKIT_ROOT:$root/tuplan_garage${PYTHONPATH:+:$PYTHONPATH}"
logdir=$(mktemp -d "$out/cpu_tests.XXXXXXXX")
echo "CPU test logs: $logdir"
failed=0
for envname in diffusion_planner flow_planner; do
  py="$root/envs/$envname/bin/python"
  "$py" -u - "$repo" <<'PY' 2>&1 | tee "$logdir/$envname.log" || failed=1
import sys, unittest
from pathlib import Path
import torch
print(f"{sys.executable} torch={torch.__version__} cuda_visible={torch.cuda.is_available()}")
assert not torch.cuda.is_available(), "Step 1 requires CPU"
tests = Path(sys.argv[1]) / "tests"
ok = True
for name in ("test_speed_gate.py", "test_flow_score.py", "test_model_contracts.py", "test_flow_reactive_review.py"):
    print(f"\n----- {name} -----", flush=True)
    suite = unittest.defaultTestLoader.discover(str(tests), pattern=name)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    ok &= result.wasSuccessful() and result.testsRun > 0 and not result.skipped
sys.exit(0 if ok else 1)
PY
done
if (( failed )); then echo "CPU test failure; see $logdir"; exit 1; fi
bash "$dir/verify.sh" --record "$head"
echo "Both CPU environments passed."
