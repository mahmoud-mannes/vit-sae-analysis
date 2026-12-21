#!/usr/bin/env bash
# Optional fresh Linux environment. Never installs in a pre-existing Python environment.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
scratch=${1:?Provide an existing private scratch directory}
test -d "$scratch"
work=$(mktemp -d "$scratch/p4-env.XXXXXXXX")
printf 'Private environment directory %s\n' "$work"
export TMPDIR="$work" PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
python3.11 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install --disable-pip-version-check -r "$here/requirements.txt"
"$py" -m pip check
"$py" "$here/environment.py"
printf 'Verified interpreter %s\n' "$py"
