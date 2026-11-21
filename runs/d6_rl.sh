#!/usr/bin/env bash
# D6 RL (#129): GRPO with a binary success reward (scripts/d6_rl.py) from the adapter given with --adapter (the
# better DAgger round by val success, rule 3 of #128), in AirSimNH at 3x clock: 12 iterations, each of 8 new train
# episodes (seed 3) flown 8 times with words sampled at temperature 1, one update over the episodes whose flights
# disagree in 4 PPO-clipped steps at lr 2e-5. Resumes from runs/d6_rl/last. Smoke first, on four seed-2 episodes the
# round-1 model failed (data/d6/dagger/r2):
#   AIRSIM_CLOCK=3 scripts/airsim.sh AirSimNH && PYTHONPATH=. .venv/bin/python scripts/d6_rl.py --adapter <adapter> \
#       --seed 2 --ids train-track-00 train-search-01 train-track-03 train-search_track-03 --iterations 1 \
#       --episodes 4 --group 4 --out runs/smoke_d6_rl
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/d6_rl
ln -sfn ../data/runs/d6_rl runs/d6_rl
pkill -f 'Binaries/Linux/[A]irSimNH' || true
sleep 5
AIRSIM_CLOCK=3 scripts/airsim.sh AirSimNH
sleep 10
PYTHONPATH=. .venv/bin/python scripts/d6_rl.py --out runs/d6_rl --resume "$@" >> runs/d6_rl/train.log 2>&1
pkill -f 'Binaries/Linux/[A]irSimNH' || true
