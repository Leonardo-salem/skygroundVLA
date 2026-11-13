# Roadmap

What the project builds, stage by stage. Each stage is a GitHub milestone with its issues; every run and decision is
in [notebook.md](notebook.md); the reference numbers are in [results.md](results.md); the current state is in
[status.md](status.md).

## Goal

A drone system an operator can talk to, for civilian rescue and inspection, with a human always in control:

1. **Find and report**: a sentence in, the matching objects' boxes out, or "no match", on RGB and thermal images.
2. **Find, confirm, follow**: the operator confirms the target, a tracker and controller follow it.
3. **Fly from language**: a model that turns the camera view and the instruction into flight commands, in
   simulation only.

## Stages

| Stage | Builds | Passes when | Status |
|---|---|---|---|
| D1 RefDrone | language grounding on drone photos: one, several or no target | all four columns above NGDINO-B on test | done: test 71.7 / 56.2 / 59.7 / 44.1 vs NGDINO-B 72.5 / 57.2 / 57.8 / 42.5, ahead on both image-level columns, within a point on the others, from a run stopped at 43% (finishing it: #58); 3.0 s per question |
| D2 DVRef | the first aerial RGB-thermal grounding set, and models trained on it | thermal beats RGB only at night, paired test | done: on test, night image-level accuracy 29.4 with RGB only, 55.3 with RGB + thermal (p 6e-229); overall 82.0 / 69.9 / 77.3 / 64.3; 0.78 s per question |
| D3 Find and track on video | the model picks the target once, a tracker follows; every answer has a confidence and the operator is asked below a threshold | time to lock, track survival and confidence measured | done: on M3OT video, tracked 5 s 61.8% on a busy dusk road (val), 96.2% on a quiet day road (test); the confidence ranks answers (AURC 27.3 vs 36.7 at random) and sends 92% of the busy-road questions to the operator at 95% accuracy; 0.81 s from sentence to tracked box |
| D4 Simulators | AirSim, then Isaac Sim with the PX4 autopilot; RGB and synthetic thermal cameras | a scripted flight runs headless in real time with the model in the loop | done: AirSim headless in real time with the D3 model in the loop (right lock 80%); Isaac Sim + PX4 flies the same loop over a realistic car park (right lock 36%), below real time there (0.33x), accepted by the owner since PX4 runs in lockstep |
| D5 Find, confirm, follow in simulation | the modular system: grounding model, tracker, controller | far above the untuned base model (6.2% success) | planned |
| D6 Flying from language | a vision-language-action model trained on expert flights | above the best fine-tuned published model (31.2%) | planned |
| D7 GPS-denied flight | the same system with GPS or the radio link lost for any reason (volcanoes, canyons, nuclear sites), positioning from cameras and motion sensors | scenarios first, then research, then design | planned |
| D8 Shared 3D semantic map | a scanning drone builds a labelled 3D map; later drones localize, plan and search with it; a relay drone where the link cannot reach | scenarios first, then research, then design | planned |

D7 and D8 are parts of the same system, not separate projects: their conditions are variants of the D5 / D6 tasks,
and their modules (`localization/`, `mapping/`) feed the same controller. See [architecture.md](architecture.md).

## Required in every stage

- Decision rules written before the results they decide; the test split read once, for the final model only.
- Models compared on the same samples with a paired test; differences under about one point are not findings.
- The final model's speed (seconds per question at batch 1, peak memory) reported next to its accuracy.
- Civilian use with a human in the loop. Losing GPS or the link is handled by how the drone behaves; no radio
  countermeasures.

## Later development

Additional features, tracked in the "Later development" milestone and not scheduled. One moves into a stage only by
the owner's decision.

- Finish the 2x RefDrone run to its full schedule (#58)
- Zoom on demand for tiny objects (#51)
- Edge optimization with FP8 and TensorRT, in the deployment repo (#52)
- A learned thermal token budget: how much thermal each question needs (#53)
- More sensors: LiDAR, altitude, gas (#54)
- Swarm behaviour beyond the shared map (#55)
