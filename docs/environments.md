# Environments

| Name | Python | Packages | Location | Used for |
|---|---|---|---|---|
| main | 3.11 | `requirements.txt` (torch 2.10, transformers 5.17, peft 0.21, fla, causal-conv1d), then `requirements-sim.txt` (AirSim's client: `uv pip install --no-build-isolation --no-deps -r requirements-sim.txt`) | `data/venv`, linked as `.venv` | everything in this repo |
| isaac | 3.11 | `requirements-isaac.txt` (Isaac Sim 5.1.0 from NVIDIA's pip index, its own torch 2.7), then Pegasus v5.1.0 editable (below) | `data/venv-isaac` | D4b: Isaac Sim, Pegasus, the flight scripts (`scripts/d4b_*.py` with `PYTHONPATH=.`); the model stays in `main` and answers through `skyground_vla.serve` |
| px4 | 3.10 | `requirements-px4.txt` (PX4's build tools; `empy` 3.x) | `data/venv-px4` | building PX4 v1.14.3 SITL |
| refdrone | 3.10 | torch 2.1 cu121, mmcv 2.2, mmdet 3.3 from RefDrone's code (install incomplete and its paths broke when the volume moved; recreate only if ever needed: its scoring is ported) | `data/venv-refdrone` | reference only |

## Isaac Sim, PX4 and Pegasus (D4b)

Set up on 2026-11-11 (Ubuntu 22.04, NVIDIA driver 580, L40). Everything lives on the data volume.

    sudo apt-get install libvulkan1 libglu1-mesa libxt6 libsm6 libxi6 libxrandr2 libxinerama1 libxcursor1 \
        cmake ninja-build python3-dev rsync zip unzip libxml2-utils file
    uv venv -p 3.11 data/venv-isaac
    uv pip install --python data/venv-isaac/bin/python -r requirements-isaac.txt \
        --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
    git clone --depth 1 -b v1.14.3 --recursive --shallow-submodules https://github.com/PX4/PX4-Autopilot.git \
        data/sim/PX4-Autopilot
    git -C data/sim/PX4-Autopilot/platforms/nuttx/NuttX/nuttx fetch --filter=tree:0 --depth=1 origin \
        'refs/tags/nuttx-*:refs/tags/nuttx-*'   # PX4's version script needs NuttX's tags
    uv venv -p 3.10 data/venv-px4 && uv pip install --python data/venv-px4/bin/python -r requirements-px4.txt
    (cd data/sim/PX4-Autopilot && PATH=$PWD/../../venv-px4/bin:$PATH make px4_sitl_default)
    git clone --depth 1 -b v5.1.0 https://github.com/PegasusSimulator/PegasusSimulator.git data/sim/PegasusSimulator
    # set px4_dir in data/sim/PegasusSimulator/extensions/pegasus.simulator/config/configs.yaml to data/sim/PX4-Autopilot
    ISAACSIM_PATH=data/venv-isaac/lib/python3.11/site-packages/isaacsim \
        uv pip install --python data/venv-isaac/bin/python -e data/sim/PegasusSimulator/extensions/pegasus.simulator

Run Isaac with `HOME=data/sim/isaac-home` (its caches and downloaded assets, about 6 GB, stay on the volume) and
`OMNI_KIT_ACCEPT_EULA=YES` (the owner accepted NVIDIA's licence on 2026-11-11). Without `libglu1-mesa` the RTX
renderer fails and cameras return empty frames. Pegasus's install adds one extension to Isaac's
`apps/isaacsim.exp.base.kit` inside `data/venv-isaac`.
