# Architecture

One page: what lives where and how data flows. Update it in every PR that changes the structure. The stages
that grow it are in [roadmap.md](roadmap.md).

## Flow

    dataset files ──> data.load(name, split) ──> samples (one schema) ──> prompts + inference ──> answers
                                                         │                                          │
                                                         └──────── metrics.<scheme>.score() <───────┘

- `skyground_vla/data/`: one module per dataset. Every loader returns the same sample schema (documented in
  `data/__init__.py`): `sensors` maps a sensor name to an image file, `targets` is a list of boxes in original pixels
  (empty when nothing matches). Nothing downstream knows which dataset a sample came from.
- `skyground_vla/metrics/`: one module per scoring scheme, ported exactly from the benchmark's own code, each with
  hand-made test cases.
- `prompts.py`: what the model is asked and how its answer is written and parsed (answer formats). The `action`
  format (D6) asks one flight step (instruction, height, position from the start, speed, last actions) and is
  answered with one word.
- `inference.py`: images to model inputs, batched generation, answers to boxes.
- `training.py`: pieces of the LoRA loop: micro-batches by image size, inputs with labels on the answer tokens only,
  the loss on the answer window, resumable state.
- `tracking.py`: single-object trackers (OpenCV CSRT, SAM 2.1 through transformers): a clip's frames and the target's
  box in the first, its box in every frame. D3 seeds them with the grounding model's answer; `track.py` scores them
  seeded with the true box (`metrics/tracking.py`: on target while the box centre is inside the true box).
- `train.py`, `eval.py`, `speed.py` (seconds per question at batch 1 by stage, peak memory): command-line tools;
  `runs/<name>.sh` holds the exact command of every run,
  `scripts/smoke.sh` the smoke test that comes before each training run. Outputs go to `runs/<name>/`, a link to
  `data/runs/<name>/` on the volume (the run script creates both first):
  `metrics.json` / `metrics.jsonl` and one `predictions.jsonl` (or `<split>-step<N>.jsonl`) per evaluation.

- `sim/`: one client module per simulator. `sim/airsim.py` (D4a) connects to a world started headless by
  `scripts/airsim.sh`, flies the drone and returns its camera views (RGB, synthetic thermal, segmentation) as images
  of the same simulation step, plus its pose. Frames from a simulator go to the same `inference` functions as dataset
  images. D4b's Isaac Sim + PX4 flight (`scripts/d4b_flight.py`) runs in its own environment (Isaac Sim pins its
  own torch), so it does not import the model: it asks `serve.py` over localhost.
- `scenarios/`: task suites the simulated agents are scored on. `scenarios/airsim_nh.py` (D5) holds the four
  DroneCATS-style tasks in AirSimNH (approach, search, track, search + track), the success rule, the episode setup
  in the simulator (spawned and painted targets, driving targets, simulated low light), and the frozen val and test
  episodes (`airsim_nh_{val,test}.jsonl`, chosen by `scripts/d5_episodes.py`) built from an inventory of the world's
  parked cars (`airsim_nh_cars.json`, from `scripts/d5_inventory.py`). D6's training episodes are its `train`
  split, generated on the fly from the west part of the map, as val's. `scenarios/colours.py` names an object's
  colour from its pixels.
- `control/`: what turns a box into flight (D5). `control/tracker.py` holds the target between model answers (OpenCV
  CSRT; a box cut by the frame's edge counts as lost), `control/follow.py` turns the tracked box into velocity
  commands through the drone's attitude and height (it undoes the tilt of the body-fixed camera, ramps the commands,
  descends when centred, declares finished low and centred), `control/search.py` the search spiral.
  `control/actions.py` (D6) is the action space a policy names: nine words, each a velocity held for one decision
  step and scaled with the height, executed with ramped commands; and the velocity labels on a fixed grid.
- `agents/`: who decides what the drone does. `agents/modular.py` (D5) asks the grounding model, acts alone above
  the confidence threshold or asks the operator, then tracks, follows and finishes; `agents/direct.py` is the
  untuned baseline where the model names one action per step, the action set D6 will learn. `scripts/d5_fly.py`
  flies either on the suite's episodes and scores them; `--trace` keeps every control step for diagnosis and for
  `scripts/d5_movie.py`, which replays a flight as a 30 fps video. `agents/expert.py` (D6) is the privileged
  expert: it knows the target's position but acts only on what the frame could show, and labels every step with a
  word and a velocity; `scripts/d6_record.py` flies it on training episodes and writes the demonstrations, which
  `data/d6expert.py` reads as samples for `train.py --answer action`; with `--adapter` the model flies instead and
  the expert labels every state it visits (DAgger), read with the demonstrations as the `d6dagger` (round 1) and
  `d6dagger2` (rounds 1 and 2) datasets. `agents/vla.py` is the VLA in the loop: the model names one word per step
  and the drone flies it (`vla.flight` flies and scores one episode); `scripts/d6_fly.py` flies it on the suite's
  episodes in the D5 runner's format, so `scripts/d5_score.py` compares it with D5. `scripts/d6_rl.py` is the RL
  step: it flies each new training episode several times with sampled words and updates the LoRA from the
  successes (`rl.py`: GRPO advantages and the clipped surrogate; `training.answer_logprobs`). `scripts/d6_movie.py`
  replays traced `d6_fly.py` flights of one episode by different models side by side as a 30 fps video.
- `serve.py`: the grounding model behind a local HTTP endpoint (a sentence and images in, boxes and confidence out),
  for simulators and later the deployment side.

Planned for the later stages, added when their first module arrives: the VLA policy in `agents/` (D6),
`localization/` (position without GPS, D7), `mapping/` (the shared 3D semantic map, D8). Both are parts of the same
system, not
separate ones: GPS-denied conditions (GPS off or degraded, link lost, compass disturbed, smoke, night) are variants of
the D5 / D6 tasks in `scenarios/`; a scanning drone builds the map in `mapping/`, labelled by the grounding model, and
later drones localize against it (`localization/`) and plan and search with it (`control/`, `agents/`).

Running and watching on a machine with a screen: [workstation.md](workstation.md).

## Recipes

Add a dataset:
1. `skyground_vla/data/<name>.py` with `load(split) -> list[dict]` in the shared schema.
2. One line in `data.load()`.
3. An entry in `docs/data.md` (source, revision, licence, location, size) and a loader test in `tests/data/`
   (split counts, schema, files exist; marked `data`).

Add a sensor:
1. A new key in each sample's `sensors` (e.g. `"depth"`), set by the loaders that have it.
2. Its role in the prompt (`prompts.py`: which image it is and what it shows; today one image, or RGB then thermal
   with boxes on the RGB image). `--sensors rgb tir` in `train.py` / `eval.py` picks the images and their order;
   `inference.load_images` reads them.
3. A decision record if it changes how images are combined.

Add a simulator:
1. A launcher in `scripts/` that starts it headless on the GPU and waits for its API.
2. `skyground_vla/sim/<name>.py` with the same calls as `sim/airsim.py` (connect, take off, frames by view name,
   pose); a shared interface only once two simulators need the same caller.
3. Its worlds or assets in `docs/data.md`, its client in `docs/environments.md`, and tests in `tests/sim/` (live ones
   marked `gpu` and skipped when no world is running).

Add a model or an answer format:
1. The model id and pinned revision in `REVISIONS`.
2. The answer format in `prompts.py` (writing for training, parsing for evaluation) with round-trip tests.
3. A smoke test before any full run.
