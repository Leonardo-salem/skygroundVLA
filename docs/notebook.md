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

## 2026-10-17 20:45  D1: RefDrone scoring ported
config: `skyground_vla/metrics/refdrone.py` from refdrone_metric.py and mmdet's bbox_overlaps (refdrone @ 86314ec).
Every predicted box counts (a VLM gives no scores; the original drops boxes scored under 0.7); an unparsed answer
misses every target, or is one FP on a no-target expression.
result: hand-made cases pass (perfect, extra box, missing box, no-target with and without boxes, unparsed, IoU
exactly 0.5, one box against duplicate targets, the four aggregate columns). On 1,500 random scenes on a coarse grid
(duplicates and equal IoUs) the IoU matrix is bit-identical to bbox_overlaps and the TP count equals the original
loop's. Ties are broken by torch.topk as in the original; in those scenes no tie ever changed a TP count.
decision: keep torch.topk for exactness; CI installs CPU torch.
