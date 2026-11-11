# Environments

| Name | Python | Packages | Location | Used for |
|---|---|---|---|---|
| main | 3.11 | `requirements.txt` (torch 2.10, transformers 5.17, peft 0.21, fla, causal-conv1d), then `requirements-sim.txt` (AirSim's client: `uv pip install --no-build-isolation --no-deps -r requirements-sim.txt`) | `data/venv`, linked as `.venv` | everything in this repo |
| refdrone | 3.10 | torch 2.1 cu121, mmcv 2.2, mmdet 3.3 from RefDrone's code (install incomplete and its paths broke when the volume moved; recreate only if ever needed: its scoring is ported) | `data/venv-refdrone` | reference only |
