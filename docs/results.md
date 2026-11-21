# Results

The reference numbers. A later change is compared with them on the same samples, never with a number from a
different split or subset. Columns are RefDrone's scoring (`metrics/refdrone.py`): F1_inst / Acc_inst / F1_img /
Acc_img, used for DVRef too. Every row names its output folder under `runs/` (outputs are not in git):
`predictions.jsonl` holds every answer and its score, `metrics.json` the columns and every setting of the
evaluation. The run scripts are `runs/*.sh`.

Compare a new run with a reference on the same split:

    PYTHONPATH=. .venv/bin/python scripts/compare.py <reference>/predictions.jsonl <new>/predictions.jsonl

It prints both runs' columns and a paired exact McNemar test on image-level correctness (expressions only the first
got right / only the second, p). Run-to-run noise is about 1 point; a difference under that, or with p >= 0.05, is
not a finding. `scripts/breakdown.py` splits the errors by target count and object size. Decisions are made on val
(and dev for RefDrone); test is read once per final model.

Base model: Qwen3.5-4B at the revision pinned in `skyground_vla/__init__.py`, thinking off, greedy, up to 1,024 new
tokens. LoRA runs use #13's recipe (notebook, 2026-10-17 21:06).

## D1: RefDrone (RGB)

val 1,428 expressions (7 without a target, all with empty captions), dev 1,811 (57 without a target; 30 train
sequences held out, #22), test 3,432 (156 without a target). Dev judges "no match", which val cannot.

| model | split | F1_inst | Acc_inst | F1_img | Acc_img | predictions |
|---|---|---|---|---|---|---|
| zero-shot, 1 MP | val | 39.99 | 24.99 | 36.14 | 22.06 | `runs/d1_zs_pixels/val_px1000000` |
| zero-shot, 1 MP | dev | 50.77 | 34.02 | 43.07 | 27.44 | `runs/d1_zs_dev/dev_px1000000` |
| LoRA, 1 MP (#13, step 1,460) | val | 50.42 | 33.77 | 40.07 | 25.42 | `runs/d1_lora/final_val` |
| **final**: LoRA, 2x upscaled (#27, step 600) | val | 52.36 | 35.53 | 38.52 | 24.23 | `runs/d1_lora_2x/step600_val` |
| **final** | dev | 67.51 | 51.14 | 54.72 | 38.87 | `runs/d1_lora_2x/step600_dev` |
| **final** | test | 71.72 | 56.17 | 59.71 | 44.09 | `runs/d1_final_test` |
| NGDINO-B (published, arXiv 2502.00392 Table 3) | test | 72.51 | 57.22 | 57.84 | 42.54 | |

Val underestimates test by about 19 points F1_inst for the final model; compare val with val. No-target dev
expressions answered "none": zero-shot 0 of 57, final 35 of 57. #13's dev score in the notebook is on the earlier
image-based dev, which overlaps its training images, so it is left out here.

## D2: DVRef (RGB + thermal, aerial)

Generated from DroneVehicle's infrared labels (#35, #36), splits by scene, 640 x 512 images. val 2,785 expressions:
day 1,203, lit night 881, night 701; 151 without a target. Two images (RGB, then thermal) with boxes on the RGB
image when thermal is used.

| model | input | F1_inst | Acc_inst | F1_img | Acc_img | Acc_img day / lit night / night | predictions |
|---|---|---|---|---|---|---|---|
| zero-shot | RGB | 59.27 | 42.11 | 51.70 | 34.87 | 41.15 / 40.86 / 16.55 | `runs/d2_zs/val_rgb` |
| zero-shot | RGB + thermal | 54.78 | 37.72 | 52.61 | 35.69 | 42.39 / 40.64 / 17.97 | `runs/d2_zs/val_rgbt` |
| thermoground S2, no DVRef training (#39) | RGB + thermal | 39.17 | 24.36 | 49.09 | 32.53 | 34.75 / 34.85 / 25.82 | `runs/d2_tg/val_s2` |
| **final** LoRA (#40, step 4,206) | RGB | 69.62 | 53.96 | 68.98 | 54.47 | 65.75 / 60.84 / 27.10 | `runs/d2_lora_rgb/final_val` |
| **final** LoRA (#40, step 4,206) | RGB + thermal | 83.83 | 72.54 | 79.44 | 67.22 | 70.91 / 69.58 / 57.92 | `runs/d2_lora_rgbt/final_val` |

S2 answers one box per sentence, as it was trained, so it cannot get the 946 expressions with several targets or
the 151 without one. On the 1,688 single-target expressions, Acc_img at night: zero-shot RGB + thermal 24.44, S2
40.36, final LoRA RGB + thermal 67.94.

Pass test (#40, set before the runs): at night, RGB + thermal beats RGB only in Acc_img by at least 1 point with
McNemar p < 0.05. Val: +30.82, 23 / 239, p 2e-46 (`runs/d2_final/decision.json`).

Test, read once for both final models:

| model | input | F1_inst | Acc_inst | F1_img | Acc_img | Acc_img day / lit night / night | predictions |
|---|---|---|---|---|---|---|---|
| **final** LoRA | RGB | 68.55 | 52.72 | 67.66 | 53.03 | 64.70 / 60.67 / 29.35 | `runs/d2_lora_rgb/final_test` |
| **final** LoRA | RGB + thermal | 82.00 | 69.88 | 77.26 | 64.32 | 68.83 / 67.16 / 55.30 | `runs/d2_lora_rgbt/final_test` |

test: 16,503 expressions on 8,774 images (night 4,790 expressions on 2,651 images), 884 without a target. Night
gain +25.95, McNemar 209 / 1,452, p 6e-229, 95% bootstrap interval over night images 24.4-27.6: D2 passes. D2's
final model is the RGB + thermal one.

## D3: M3OT (find and track on video)

M3OT (#72, #73): queries generated from the RGB labels at one start frame per second, the target labelled for the
next 5 s and clear of the image border (#88). val 90 queries (scene 08, dusk, 89 with a target), test 64 (scene 03,
day, 53 with a target). Two images (RGB, then infrared) when thermal is used; boxes refer to the RGB image. Earlier
val predictions (111 queries before #88) are rescored on the 90 current ids.

Grounding, val:

| model | input | F1_inst | Acc_inst | F1_img | Acc_img | predictions |
|---|---|---|---|---|---|---|
| zero-shot | RGB | 37.99 | 23.45 | 54.84 | 37.78 | `runs/d3_lock_probe/val_zs_rgb` |
| D2 final, no M3OT training | RGB | 20.22 | 11.80 | 33.64 | 21.11 | `runs/d3_lock_probe/val_d2_rgb` |
| D2 final, no M3OT training | RGB + thermal | 8.99 | 5.26 | 16.49 | 10.00 | `runs/d3_lock_probe/val_d2_rgbt` |
| M3OT LoRA (#83, step 106) | RGB | 47.19 | 31.39 | 64.12 | 47.78 | `runs/d3_lora_rgb/final_val` |
| **final** M3OT LoRA (#83, step 106) | RGB + thermal | 52.81 | 36.36 | 69.12 | 53.33 | `runs/d3_lora_rgbt/final_val` |

Find and track (#77): the model answers once on the start frame; a right lock is one box whose centre lies inside
the target's true box; SAM 2.1 tiny (#76) follows the model's box for 5 s (50 frames); tracked = a right lock still
on target after 5 s. Percent of target queries, always answering:

| model | input | val right lock | val tracked | test right lock | test tracked | tracks |
|---|---|---|---|---|---|---|
| D2 final | RGB | 42.70 | 39.33 | | | `runs/d3_find_track/val_d2_rgb` |
| D2 final | RGB + thermal | 41.57 | 34.83 | | | `runs/d3_find_track/val_d2_rgbt` |
| M3OT LoRA | RGB | 61.80 | 61.80 | 92.45 | 92.45 | `runs/d3_find_track/val_d3_rgb`, `runs/d3_test/d3_rgb` |
| **final** M3OT LoRA | RGB + thermal | 62.92 | 61.80 | 96.23 | 96.23 | `runs/d3_find_track/val_d3_rgbt`, `runs/d3_test/d3_rgbt` |
| tracker seeded with the true box | | | 97.70 | | 100.00 | `runs/d3_tracker/val_sam2.1-tiny`, `runs/d3_test/truth_sam2.1-tiny` |

Test grounding (read once, `runs/d3_test/eval_d3_*`): RGB + thermal 96.23 / 93.94 / 98.08 / 96.88, RGB 92.45 /
88.24 / 96.08 / 93.75. RGB + thermal vs RGB, tracked: val 8 / 8 (p 1.0), test 2 / 0 (p 0.5). Test is far easier
than val (median 3 vehicles in view vs 13.5, targets 21.4 px vs 12.6); val is the estimate for a busy road.

Confidence and operator threshold (#75): `conf_mean` (geometric mean of the answer tokens' probabilities) ranks
better than `conf_min` on val, AURC 27.27 vs 37.71 (random 36.67); RGB only 33.10. Threshold for 95% right on val:
0.7048. At it, val answers 7 of 90 queries alone (all right) and test 26 of 64 (25 right, 96.2%). Test has too few
errors (2) to rank confidences.

Trackers seeded with the true box (#76), survived 5 s, val 87 / train scenes 724 episodes: SAM 2.1 tiny 97.70 /
98.90 (22.7-23.9 ms per frame, 1.5 GB), SAM 2.1 small 94.25 / 99.17, CSRT (CPU) 96.55 / 96.41.

## D5: find, confirm, follow in AirSimNH (simulation)

Our own suite (#109, #119): four DroneCATS-style tasks in AirSimNH, 80 test episodes (20 per task, half simulated
low light), each flown twice; success = within 5 m of the target, declared finished, under 120 s, no collision.
Grounding model D3 (RGB + synthetic thermal), operator asked below confidence 0.6823 (#110). Test read once
(`data/runs/d5_test`, `scripts/d5_score.py`), 95% Wilson intervals:

| Agent | All | Approach | Search | Track | Search + track | Day | Low light |
|---|---|---|---|---|---|---|---|
| Modular agent (D5) | **82.5** [75.9, 87.6] | 92.5 | 95.0 | 90.0 | 52.5 | 86.2 | 78.8 |
| Untuned Qwen3.5-4B, direct actions | 0.0 [0.0, 2.3] | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Paired over the 160 flights: 132 / 0, McNemar p 3.7e-40. Modular agent: no collisions, median 41.8 s to success,
17.6 model calls and 3.3 operator questions per flight, 0.27 s per model answer. Last val round (20 episodes, once):
70.0. The episodes are ours, not DroneCATS's (unreleased), and the agent has operator help, so the numbers are not
comparable with DroneCATS's (best 64.4 for Gemini 3.7 Flash, 31.2 for NAVER's fine-tuned 2B, 6.2 for the untuned
Qwen3.5-4B there).

Grounding probe (#110, 300 val frames, 100 without the target): right over all frames D3 81.0, D1 76.0, base model
zero-shot 57.0 (it answers "none" on 1 of 100 frames without the target; D3 on 76).

## D6: the VLA flies in AirSimNH (simulation)

Qwen3.5-4B + LoRA names one word per step, about once a second (forward, back, left, right, up, down, yaw left, yaw
right, finished). It sees the RGB and synthetic thermal frames, the instruction and its last five words (#126). It is
trained on the privileged expert's flights (SFT, #127), then on the states it visited itself, relabelled by the
expert (DAgger, #128). RL (#129) is built but was not run (owner, 2026-11-21). Same suite, episodes and scoring as D5.

Val (20 episodes, flown twice):

| Model | Val success |
|---|---|
| Untuned Qwen3.5-4B | 0.0 (0 / 40) |
| SFT | 67.5 (27 / 40) |
| + DAgger round 1 (final) | **95.0** (38 / 40) |
| + DAgger round 2 | 92.5 (37 / 40) |
| + RL | not run |

Test, read once (`data/runs/d6_test/dagger1`), 95% Wilson intervals, on the same 160 flights as D5:

| Agent | All | Approach | Search | Track | Search + track | Day | Low light |
|---|---|---|---|---|---|---|---|
| VLA, DAgger round 1 (D6) | **82.5** [75.9, 87.6] | 82.5 | 97.5 | 92.5 | 57.5 | 76.2 | 88.8 |
| Modular agent (D5) | 82.5 [75.9, 87.6] | 92.5 | 95.0 | 90.0 | 52.5 | 86.2 | 78.8 |
| Untuned Qwen3.5-4B, direct actions | 0.0 [0.0, 2.3] | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Paired over the 160 flights: against D5 13 / 13, McNemar p 1; against the untuned model 132 / 0, p 3.7e-40. The
VLA had no collisions and asked the operator nothing (D5 asked 3.3 times per flight). Median 44.3 s to success, 54.0
model calls per flight, 0.26 s per decision (p90 0.33 s; adapter merged, batch 1, RGB + thermal), peak GPU memory
8.7 GB. That is above NAVER's fine-tuned 2B (31.2) and the frontier models in DroneCATS (55.0 to 64.4). The episodes
are ours, not DroneCATS's (unreleased), so the comparison is indicative.

The 28 failed flights:
- Daylight approach, 7 flights: the target is a parked car among other parked cars. In 6 of them the drone stopped
  above another car and said finished; one ran out of time. The test's parked targets are cars never seen in
  training.
- Search + track, 17 flights: time up after losing the car. 12 of those flights also failed for D5.
- Search and track, 4 flights: time up.

The gap between day and low light comes from those parked-car episodes, not from the light.

## Speed

Milliseconds per question at batch 1, adapter merged, bf16, one L40: median and p90 over 200 val questions after 5
warm-up ones (`speed.py`).

| model | visual tokens | new tokens | vision + prefill | decode | total | peak GB | measurement |
|---|---|---|---|---|---|---|---|
| D1 final (2x, 6 MP cap) | 4,080 | 50 | 704 | 2,209 (8,434) | 3,001 (9,274) | 9.9 | `runs/d1_speed/final_2x` |
| D1 #13 (1 MP) | 943 | 33 | 120 | 1,449 (6,445) | 1,595 (6,597) | 8.8 | `runs/d1_speed/lora_1x` |
| D2 final, RGB only | 320 | 16 | 89 | 669 (6,021) | 772 (6,117) | 8.6 | `runs/d2_speed/rgb` |
| D2 final, RGB + thermal | 640 | 16 | 94 | 658 (5,843) | 777 (5,957) | 8.7 | `runs/d2_speed/rgbt` |
| D3 final, RGB only (M3OT, 90 val questions) | 320 | 16 | 88 | 658 (661) | 762 (776) | 8.6 | `runs/d3_find_track/speed_d3_rgb` |
| D3 final, RGB + thermal (M3OT, 90 val questions) | 640 | 16 | 95 | 653 (663) | 785 (846) | 8.7 | `runs/d3_find_track/speed_d3_rgbt` |
| D6 final, RGB + thermal (one word per decision, 8,634 test decisions in flight) | - | - | - | - | 260 (334) | 8.7 | `data/runs/d6_test/dagger1`, peak from `data/runs/d6_speed/dagger1` |

Decoding costs ~45 ms per new token, so latency grows with the number of boxes in the answer.
