# skygroundVLA

Language-driven drone perception, and later autonomy, with RGB and thermal cameras. An operator describes an object
("the white van next to the bus"); the system finds every matching object in the drone's camera view, or reports
that nothing matches. Later stages follow the confirmed target and fly from language in simulation.

It continues [thermoground](https://github.com/Leonardo-salem/theromoground) (frozen at `v1.0-phase1`), which
reached test Acc@0.5 88.50 / 87.79 / 83.22 on RGBT-GroundBench with Qwen3.5-4B, RGB and thermal as two images.

Status: scaffold; first benchmark RefDrone. See [docs/status.md](docs/status.md) and
[docs/architecture.md](docs/architecture.md).

## Layout

    skyground_vla/   package: data/ (one module per dataset), metrics/ (one module per scoring scheme)
    tests/           mirrors the package; markers gpu and data
    docs/            architecture, data catalog, environments, decisions, notebook, status
    runs/            one script per run (tracked); outputs in runs/<name>/ (untracked)

## Setup

    uv venv --python 3.11 data/venv && ln -s data/venv .venv
    uv pip install -r requirements.txt -e ".[dev]"
    pytest -m "not gpu and not data"

Data and checkpoints are listed in [docs/data.md](docs/data.md); the environments that cannot share `.venv` in
[docs/environments.md](docs/environments.md).
