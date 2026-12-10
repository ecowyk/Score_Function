#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$dir/../.." && pwd)
out=/home/data/wyk/dataset/nuplan/exp/b4096_launch_gate_1210/tooling
cd "$repo"
# The run receipt should identify the exact committed planner and queue that passed.
git diff --quiet HEAD -- score_function flow_score urban_driver_score native_planner_score \
    configs scripts tests sim_score_planner.sh || {
  echo "Tracked code differs from HEAD in $repo. Inspect git diff HEAD before running." >&2
  exit 1
}
/home/data/wyk/envs/diffusion_planner/bin/python - "$out" "$(git rev-parse HEAD)" "$(git rev-parse 'HEAD^{tree}')" "$@" <<'PY'
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

directory, head, tree, *args = sys.argv[1:]
path = Path(directory) / "tested.json"
identity = {"head": head, "source_manifest": tree}
if args == ["--record", head]:
    with NamedTemporaryFile(mode="w", dir=directory, delete=False) as f:
        json.dump(identity, f, indent=2)
        f.write("\n")
    os.replace(f.name, path)
elif args:
    sys.exit("Repository revision changed during the tests.")
elif not path.exists() or json.loads(path.read_text()) != identity:
    sys.exit("Run bash scripts/launch_gate_1210/test.sh for this commit first.")
PY
