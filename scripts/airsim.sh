#!/usr/bin/env bash
# Start an AirSim 1.8.1 world headless on the GPU (Vulkan, no display) and wait for its API on port 41451 (#97).
#   scripts/airsim.sh AirSimNH          # or Blocks; stop it with: pkill -f 'Binaries/Linux/[A]irSimNH'
# Settings come from scripts/airsim_settings.json (cameras at 640 x 512, the size of the D2 / D3 data), and Unreal's
# user folder stays on the data volume. Log: data/sim/<world>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
world=${1:?world: AirSimNH or Blocks}
root=data/sim/airsim-1.8.1
case $world in
    Blocks) launcher=$root/LinuxBlocks1.8.1/LinuxNoEditor/Blocks.sh ;;
    *) launcher=$root/$world/LinuxNoEditor/$world.sh ;;
esac
chmod +x "$launcher"
mkdir -p data/sim/userdir
nohup "$launcher" -RenderOffScreen -nosound -userdir="$PWD/data/sim/userdir" -settings="$PWD/scripts/airsim_settings.json" \
    > "data/sim/$world.log" 2>&1 &
for _ in $(seq 60); do
    if ss -ltn | grep -q ':41451 '; then echo "$world ready on port 41451"; exit 0; fi
    sleep 2
done
echo "$world did not open port 41451 within 120 s; see data/sim/$world.log" >&2
exit 1
