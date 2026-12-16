#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [[ ! -d "$here/scripts/eval1216" ]]; then here="$(cd "$here/../.." && pwd)"; fi
cd "$here"
case " $* " in
 *" --status "*|*" --watch "*|*" --help "*|*" -h "*) ;;
 *) if [[ -f SHA256SUMS ]]; then sha256sum --quiet --check SHA256SUMS; fi ;;
esac
exec bash scripts/eval1216/run.sh "$@"
