# Notebook

One dated entry per run or decision.

## 2026-10-17 20:20  repository created
config: new private repo for all drone work (docs/decisions/0001-repositories.md); thermoground frozen at
v1.0-phase1; code from it is copied, not imported.
result: scaffold: package with data/ and metrics/, one sample schema (0002), architecture map with recipes, data
catalog, environments, CI (ruff + CPU tests).
decision: Phase 2 plan D0-D6 as agreed with the owner on 2026-10-17 (simulators: 0003).

## 2026-10-17 20:20  D0: benchmarks, data and licences (done in thermoground, summarized here)
result: RefDrone (arXiv 2502.00392): 17,900 expressions on VisDrone images, one / several / no target; annotations
CC BY 4.0, VisDrone images research only; scoring is instance and image accuracy and F1 at IoU 0.5 (score threshold
0.7, greedy matching, image-level credit only when every box of an expression is right); best published NGDINO-B
44.08 / 62.59 / 68.20 / 57.22 (column names still to confirm in the paper). DroneVehicle: 28,439 aerial
RGB-infrared pairs, detection labels only. DroneCATS (arXiv 2609.01404): MLLMs in a drone control loop in AirSim;
Qwen3.5-4B 6.2% success, frontier models 46 to 64%, NAVER's fine-tuned 2B 31.2%; code not released yet. No aerial
RGB-thermal grounding benchmark exists.
decision: by the owner's choice published baselines are not reproduced; their scoring code is ported exactly and
tested on hand-made cases. Next: D1 on RefDrone.
