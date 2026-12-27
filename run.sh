#!/bin/sh
set -eu
cd "$(dirname "$0")"
python_bin=${PERIPHERAL_PYTHON:-python3}
run_python() {
  mode=$1
  shift
  env -i PATH=/usr/bin:/bin "$python_bin" -IBS run.py "$mode" "$@"
}
mode=${1:-demo}
if [ "$#" -gt 0 ]; then shift; fi
case "$mode" in
  demo|test) run_python "$mode" "$@" ;;
  render) run_python demo "$@" | env -i PATH=/usr/bin:/bin TZ=UTC node render.cjs "${PERIPHERAL_MODULES:-node_modules}" ;;
  *) echo "Use demo, test or render" >&2; exit 2 ;;
esac
