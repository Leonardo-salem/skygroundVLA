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

## Speed

Milliseconds per question at batch 1, adapter merged, bf16, one L40: median and p90 over 200 val questions after 5
warm-up ones (`speed.py`).

| model | visual tokens | new tokens | vision + prefill | decode | total | peak GB | measurement |
|---|---|---|---|---|---|---|---|
| D1 final (2x, 6 MP cap) | 4,080 | 50 | 704 | 2,209 (8,434) | 3,001 (9,274) | 9.9 | `runs/d1_speed/final_2x` |
| D1 #13 (1 MP) | 943 | 33 | 120 | 1,449 (6,445) | 1,595 (6,597) | 8.8 | `runs/d1_speed/lora_1x` |
| D2 final, RGB only | 320 | 16 | 89 | 669 (6,021) | 772 (6,117) | 8.6 | `runs/d2_speed/rgb` |
| D2 final, RGB + thermal | 640 | 16 | 94 | 658 (5,843) | 777 (5,957) | 8.7 | `runs/d2_speed/rgbt` |

Decoding costs ~45 ms per new token, so latency grows with the number of boxes in the answer.
