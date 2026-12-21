#!/usr/bin/env bash
set -euo pipefail
umask 077
source env.sh
guard
stage="${1:?stage required}"
[[ "$stage" =~ ^[a-z0-9_]+$ ]] || exit 2
exec 9>project.lock
flock -n 9 || { echo 'Another project stage running'; exit 1; }
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo 'GPU busy'; exit 1; }
# The frame experiments verify both checkpoints in frame_run.start(),
# and never need the ImageNet validation shard.
if [[ "$stage" != frame_* ]]; then python3 fetch.py; fi
echo "$$" > "$stage.pid"
trap 'echo $? > "results/$stage.exit"' EXIT
date -u
python3 -u "$stage.py"
date -u
