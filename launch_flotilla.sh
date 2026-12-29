#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# Sync once, then run Python directly so each PID belongs to a worker.
python_bin=$(uv run --locked python -c 'import sys; print(sys.executable)')
pids=()
cleanup() {
  if (( ${#pids[@]} )); then
    kill -TERM -- "${pids[@]}" 2>/dev/null || true
    wait || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for cfg in ./cfg/worker.*.toml; do
  "$python_bin" -m simple_flotilla.worker --cfg_path="$cfg" &
  pids+=("$!")
done

# If any worker exits, stop the incomplete fleet and propagate the status.
wait -n
