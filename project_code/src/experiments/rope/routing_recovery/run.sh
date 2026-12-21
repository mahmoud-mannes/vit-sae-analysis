#!/usr/bin/env bash
# Start in a private executable tmpfs on a fresh Linux GPU node.
set -euo pipefail
umask 077
suite="${1:-original}"
case "$suite" in
    original|followup|baselines|window|frame|all) ;;
    *) echo "Usage: bash run.sh [original|followup|baselines|window|frame|all]" >&2; exit 2 ;;
esac
[[ "$(stat -c %u .)" == "$UID" && "$(stat -c %a .)" == 700 ]]
[[ -f PROTOCOL.md && -f ADAPTIVE.md && -f wheels.lock ]]
sha256sum --check CODE.sha256
source env.sh
guard
if [[ ! -f deps/.ready ]]; then
    case "$suite" in
        all) guard 6000000000 ;;
        frame) guard 3800000000 ;;
        baselines|window) guard 4500000000 ;;
        *) guard 4300000000 ;;
    esac
    python3 -m pip install --no-compile --no-deps --only-binary=:all: --require-hashes -t deps -r wheels.lock >setup.log 2>&1
    touch deps/.ready
fi
python3 - <<'PY'
from recovery_common import *
import torchvision
assert torch.cuda.is_available() and timm.__version__=='1.0.29'
assert torch.__version__.split('+')[0]=='2.7.0' and torchvision.__version__.split('+')[0]=='0.22.0'
check()
PY
if [[ "$suite" != frame ]]; then python3 -u fetch.py >fetch.log; fi
if [[ "$suite" != baselines && "$suite" != window && "$suite" != frame ]]; then
    python3 -u pets.py >results/pets.log
    echo 'b13c67a62051f66623e1f6d09162a4db3914d07b84d2a5530aac05d74068df47  inputs/pets.zip' | sha256sum -c -
fi

run_stages() {
    local stage
    for stage in "$@"; do
        if [[ -f "results/$stage.exit" && "$(cat "results/$stage.exit")" == 0 ]]; then continue; fi
        bash launch.sh "$stage" >"results/$stage.log" 2>&1 || { tail -25 "results/$stage.log"; exit 1; }
    done
}

if [[ "$suite" == original || "$suite" == all ]]; then
    python3 -u matched_data.py >results/extra.log
    echo 'ad51a8f73b3b8f44914c2b661774aecdaec0bac54c7ec37c33983af15b4b8bb7  inputs/extra.zip' | sha256sum -c -
    run_stages dose dense transfer confirm matched audit spatial bridge
    python3 stats.py
    python3 extra_stats.py
    python3 profiles.py
    python3 validate.py
    python3 export_pairs.py
fi

if [[ "$suite" == followup || "$suite" == all ]]; then
    python3 -u fresh_pets.py >results/distance_data.log
    echo '2ac8aab3729e4aae9862fca7f4ae94e28e6d6bde1fc01674d611e149d63efa4b  inputs/distance.zip' | sha256sum -c -
    python3 check_followup.py
    run_stages coords localize distance offset audit_followup
    python3 -u gate_data.py >results/gate_data.log
    echo 'd5261e68b4221a227926aeef75487950c33f47f3df31887db5dec0c2b3b4ada3  inputs/gate.zip' | sha256sum -c -
    run_stages gate scale_bias intact_bias
    python3 validate_followup.py
    python3 followup_stats.py
fi
if [[ "$suite" == baselines || "$suite" == window || "$suite" == all ]]; then
    python3 -u onset_data.py >results/onset_inputs.log
    echo 'fb87a947a3af6521c80b5fb52576863cb9735664cb006a05d81c8f159d0082fb  inputs/onset_pets.zip' | sha256sum -c -
fi
if [[ "$suite" == baselines || "$suite" == all ]]; then
    run_stages onset onset_control onset_shuffle onset_threshold
    python3 onset_stats.py
fi
if [[ "$suite" == window || "$suite" == all ]]; then
    run_stages window_run window_check
    python3 window_stats.py
fi
if [[ "$suite" == frame || "$suite" == all ]]; then
    python3 -u frame_data.py >results/frame_inputs.log
    run_stages frame_run frame_extra frame_refit frame_conflict
    python3 frame_stats.py
fi
echo "Completed routing recovery ($suite)"
