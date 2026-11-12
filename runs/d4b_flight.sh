#!/usr/bin/env bash
# D4b (#101): a PX4 drone in Isaac Sim over the Rivermark car park, the D3 model (RGB only: Isaac has no thermal
# camera yet) in the loop through the local model server, recorded. Isaac runs with HOME on the volume (its caches)
# and the owner's acceptance of NVIDIA's licence.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/runs/d4b_flight
ln -sfn ../data/runs/d4b_flight runs/d4b_flight
out=runs/d4b_flight/rgb
[ -f $out/metrics.json ] && exit 0
mkdir -p $out
pkill -9 -f 'px4_sitl_default/bin/px[4]' || true
.venv/bin/python -m skyground_vla.serve --adapter runs/d3_lora_rgb/step-106 --sensors rgb --port 8765 > $out/serve.log 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; pkill -9 -f "px4_sitl_default/bin/px[4]" || true' EXIT
for _ in $(seq 150); do ss -ltn | grep -q ':8765 ' && break; sleep 2; done
HOME=$PWD/data/sim/isaac-home OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD data/venv-isaac/bin/python scripts/d4b_flight.py \
    --out $out "$@" > $out/flight.log 2>&1
