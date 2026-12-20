#!/usr/bin/env bash
# Start in a private executable tmpfs on a fresh Linux GPU node.
set -euo pipefail
umask 077
[[ "$(stat -c %u .)" == "$UID" && "$(stat -c %a .)" == 700 ]]
[[ -f PROTOCOL.md && -f ADAPTIVE.md && -f wheels.lock ]]
sha256sum --check CODE.sha256
source env.sh
guard
if [[ ! -f deps/.ready ]]; then
    guard 4300000000
    python3 -m pip install --no-compile --no-deps --only-binary=:all: --require-hashes -t deps -r wheels.lock >setup.log 2>&1
    touch deps/.ready
fi
python3 - <<'PY'
from common import *
import torchvision
assert torch.cuda.is_available() and timm.__version__=='1.0.29'
assert torch.__version__.split('+')[0]=='2.7.0' and torchvision.__version__.split('+')[0]=='0.22.0'
check()
PY
python3 -u fetch.py >fetch.log
python3 -u pets.py >results/pets.log
python3 -u matched_data.py >results/extra.log
echo 'b13c67a62051f66623e1f6d09162a4db3914d07b84d2a5530aac05d74068df47  inputs/pets.zip' | sha256sum -c -
echo 'ad51a8f73b3b8f44914c2b661774aecdaec0bac54c7ec37c33983af15b4b8bb7  inputs/extra.zip' | sha256sum -c -
for stage in dose dense transfer confirm matched audit spatial bridge; do
    if [[ -f "results/$stage.exit" && "$(cat "results/$stage.exit")" == 0 ]]; then continue; fi
    bash launch.sh "$stage" >"results/$stage.log" 2>&1 || { tail -25 "results/$stage.log"; exit 1; }
done
python3 stats.py
python3 extra_stats.py
python3 profiles.py
python3 validate.py
python3 export_pairs.py
echo 'Completed Priority 4 extension'
