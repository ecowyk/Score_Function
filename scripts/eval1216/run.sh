#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="${WSD_ROOT:-/home/data/wyk}"
args=("$@")
for ((i=0; i<$#; i++)); do
  case "${args[$i]}" in
    --root) root="${args[i+1]}" ;;
    --root=*) root="${args[$i]#--root=}" ;;
  esac
done
python="${WSD_PYTHON:-$root/envs/diffusion_planner/bin/python}"
if [[ ! -x "$python" ]]; then
  case " $* " in
    *" --help "*|*" --status "*|*" --watch "*|*" -h "*) python=python3 ;;
    *) echo "Missing $python. Set WSD_PYTHON to the existing DP interpreter." >&2; exit 1 ;;
  esac
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PLANR1_OFFLINE=1
export PYTHONPATH="$here:$here/../planr1_hard:$here/../flowdrive_matrix:$here/../.."
exec "$python" -u "$here/suite.py" "$@"
