# Running on the workstation

How to run and watch the trained models and the simulators on a workstation with a screen: Ubuntu 22.04 or 24.04
and one NVIDIA RTX GPU (written for an RTX A4000, 16 GB). Training stays on the cloud VM; nothing here trains.

## What runs where

| Part | GPU memory | Notes |
|---|---|---|
| Grounding model (Qwen3.5-4B + LoRA adapter, bf16) | about 9 GB | answers in about 0.8 s at batch 1 on an L40; slower on an A4000 |
| AirSim (AirSimNH) | 1-2 GB | together with the model: fits in 16 GB |
| Isaac Sim + Pegasus + PX4 | 6-10 GB in the Rivermark scene | together with the model: too tight; let the VM answer (below) |

## 1. Code and the main environment

    git clone https://github.com/Leonardo-salem/skygroundVLA.git && cd skygroundVLA
    mkdir -p data && curl -LsSf https://astral.sh/uv/install.sh | sh   # uv, if not installed
    uv venv -p 3.11 data/venv && ln -sfn data/venv .venv
    uv pip install --python .venv/bin/python -r requirements.txt
    uv pip install --python .venv/bin/python --no-build-isolation --no-deps -r requirements-sim.txt
    uv pip install --python .venv/bin/python -e . --no-deps

`requirements.txt` pins Linux x86_64 CUDA 12 builds (torch 2.10, causal-conv1d); the NVIDIA driver must support
CUDA 12.8. The base model (about 9 GB) downloads on first use into `data/hf`.

## 2. The trained adapters

They are not in git. Copy the ones you need from the VM (about 124 MB each):

    mkdir -p data/runs/d3_lora_rgbt data/runs/d3_lora_rgb
    scp -r ubuntu@<VM-IP>:skygroundVLA/data/runs/d3_lora_rgbt/step-106 data/runs/d3_lora_rgbt/
    scp -r ubuntu@<VM-IP>:skygroundVLA/data/runs/d3_lora_rgb/step-106 data/runs/d3_lora_rgb/
    mkdir -p runs && ln -sfn ../data/runs/d3_lora_rgbt runs/d3_lora_rgbt && ln -sfn ../data/runs/d3_lora_rgb runs/d3_lora_rgb

`d3_lora_rgbt` takes RGB + thermal (D3's model), `d3_lora_rgb` RGB only.

## 3. AirSim, in a window

    sudo apt-get install libvulkan1 ffmpeg
    mkdir -p data/sim/airsim-1.8.1 && cd data/sim/airsim-1.8.1
    curl -LO https://github.com/microsoft/AirSim/releases/download/v1.8.1/AirSimNH.zip && unzip -q AirSimNH.zip && cd ../../..
    scripts/airsim.sh AirSimNH window

A window opens behind the drone. Then, in another terminal, the recorded D4a flight with the model in the loop (it
also writes a video):

    PYTHONPATH=. .venv/bin/python scripts/d4_movie.py --adapter runs/d3_lora_rgbt/step-106 --out data/movie.mp4

Stop the world with `pkill -f 'Binaries/Linux/[A]irSimNH'`.

## 4. Isaac Sim + PX4, in a window

Install Isaac Sim 5.1, PX4 1.14.3 and Pegasus 5.1 with the commands in [environments.md](environments.md) ("Isaac
Sim, PX4 and Pegasus"). Accepting NVIDIA's licence is yours to do: `OMNI_KIT_ACCEPT_EULA=YES` below says you have.
Then write the car layout once (it regenerates the VM's layout exactly):

    HOME=$PWD/data/sim/isaac-home OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=. data/venv-isaac/bin/python \
        scripts/d4b_scene.py --out data/sim/rivermark_cars.json

The model and Isaac Sim do not fit in 16 GB together, so let the VM answer. On the VM, start the model server:

    .venv/bin/python -m skyground_vla.serve --adapter runs/d3_lora_rgb/step-106 --sensors rgb --port 8765

On the workstation, forward that port over SSH and fly:

    ssh -N -L 8765:127.0.0.1:8765 ubuntu@<VM-IP> &
    HOME=$PWD/data/sim/isaac-home OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=. data/venv-isaac/bin/python \
        scripts/d4b_flight.py --window --out data/isaac_flight

Each answer then also travels over the internet, so the simulator waits a little longer per question; the flight is
unchanged (PX4 runs in lockstep).
