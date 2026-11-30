# skygroundVLA

Language-driven drone perception and autonomy with RGB and thermal cameras. An operator describes an object
("the white van next to the bus"); the system finds every matching object in the drone's camera view, or reports
that nothing matches, and follows the confirmed target. The current stage is a vision-language-action model (VLA):
Qwen3.5-4B + LoRA, trained with SFT and DAgger, flies from a language instruction in simulation with 82.5% success on
160 test flights (0% for the same model without fine-tuning).

It continues [thermoground](https://github.com/Leonardo-salem/thermoground) (frozen at `v1.0-phase1`), which
reached test Acc@0.5 88.50 / 87.79 / 83.22 on RGBT-GroundBench with Qwen3.5-4B, RGB and thermal as two images.

The stages, from finding objects in photos to flying from language without GPS, are in
[docs/roadmap.md](docs/roadmap.md); the current state in [docs/status.md](docs/status.md); every reference number in
[docs/results.md](docs/results.md).

## Layout

    skyground_vla/   package
      data/          one module per dataset, all in one sample format (RefDrone, DroneVehicle, DVRef, M3OT)
      metrics/       one module per scoring scheme, and the paired test
      prompts.py     what the model is asked and how answers are parsed
      inference.py   images to model inputs, batched generation, answers to boxes
      training.py    pieces of the fine-tuning loop
      train.py       training command line
      eval.py        evaluation command line
    scripts/         data preparation and analysis tools
    runs/            one script per experiment (tracked); runs/<name> links to its outputs in data/runs/<name>/
    tests/           mirrors the package; markers gpu and data
    docs/            roadmap, architecture, data catalog, environments, decisions, results, notebook, status

## Where to start reading

[docs/roadmap.md](docs/roadmap.md), then [docs/architecture.md](docs/architecture.md) and the decision records in
[docs/decisions/](docs/decisions/). In the code, follow one sample: `data/__init__.py` (the sample format), a loader
(`data/refdrone.py`), `prompts.py`, `inference.py`, `metrics/refdrone.py`, `eval.py`; then `training.py` and
`train.py`. `runs/*.sh` hold the exact command of every experiment, and [docs/notebook.md](docs/notebook.md) tells
the story in order.

## Setup

    uv venv --python 3.11 data/venv && ln -s data/venv .venv
    uv pip install -r requirements.txt -e ".[dev]"
    pytest -m "not gpu and not data"

Data and checkpoints are listed in [docs/data.md](docs/data.md); the environments that cannot share `.venv` in
[docs/environments.md](docs/environments.md).
