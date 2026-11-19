#!/usr/bin/env bash
# Start an AirSim 1.8.1 world on the GPU and wait for its API on port 41451 (#97). Headless by default (Vulkan, no
# display); with "window" as the second argument it opens a window that follows the drone, for a machine with a
# screen; with "cv" it starts without a drone (ComputerVision mode): the camera sits exactly where it is put, level,
# with no physics, for still frames (#110).
#   scripts/airsim.sh AirSimNH          # or Blocks; stop it with: pkill -f 'Binaries/Linux/[A]irSimNH'
#   scripts/airsim.sh AirSimNH window
#   scripts/airsim.sh AirSimNH cv
#   AIRSIM_CLOCK=3 scripts/airsim.sh AirSimNH   # simulated time runs 3x faster than the wall clock (recording)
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
settings=$PWD/scripts/airsim_settings.json
display=(-RenderOffScreen)
if [ "${2:-}" = window ]; then
    # the same settings with a camera that follows the drone instead of no main view
    sed 's/"ViewMode": "NoDisplay"/"ViewMode": "FlyWithMe"/' "$settings" > data/sim/airsim_settings_window.json
    settings=$PWD/data/sim/airsim_settings_window.json
    display=(-windowed -ResX=1280 -ResY=720)
elif [ "${2:-}" = cv ]; then
    sed 's/"SimMode": "Multirotor"/"SimMode": "ComputerVision"/' "$settings" > data/sim/airsim_settings_cv.json
    settings=$PWD/data/sim/airsim_settings_cv.json
fi
if [ -n "${AIRSIM_CLOCK:-}" ]; then
    sed "s/\"ClockSpeed\": 1.0/\"ClockSpeed\": $AIRSIM_CLOCK/" "$settings" > data/sim/airsim_settings_clock.json
    settings=$PWD/data/sim/airsim_settings_clock.json
fi
nohup "$launcher" "${display[@]}" -nosound -userdir="$PWD/data/sim/userdir" -settings="$settings" \
    > "data/sim/$world.log" 2>&1 &
for _ in $(seq 60); do
    if ss -ltn | grep -q ':41451 '; then echo "$world ready on port 41451"; exit 0; fi
    sleep 2
done
echo "$world did not open port 41451 within 120 s; see data/sim/$world.log" >&2
exit 1
