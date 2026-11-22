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

## 2026-10-17 20:43  D1: RefDrone's published columns, read from the paper
config: arXiv 2502.00392 v1, v2 and v3 (24 Nov 2025, the CVPR 2026 Findings version); RefDrone's config scores
`RefDrone_test_mdetr.json`, so the paper's numbers are test.
result: the four numbers noted in D0 (NGDINO-B 44.08 / 62.59 / 68.20 / 57.22) are v3 Table 7: accuracy on small,
medium and large objects, and overall Acc_inst. The main fine-tuning table (v3 Table 3) reports F1_inst / Acc_inst
/ F1_img / Acc_img: NGDINO-B 72.51 / 57.22 / 57.84 / 42.54, NGDINO-T 71.11 / 55.52 / 56.51 / 41.20, GDINO-B
69.75 / 53.95 / 56.95 / 41.81. Zero-shot (Table 2): Qwen3-VL-4B 48.68 / 32.31 / 47.78 / 32.28, Qwen3-VL-8B
51.66 / 35.13 / 46.36 / 31.85, Rex-Omni 3B 54.06 / 37.10 / 43.90 / 28.52, best Qwen3-VL-235B 58.79 / 41.93 /
52.16 / 36.89. v1 and v2 had far lower fine-tuned numbers (NGDINO-B 34.44 / 21.76 / 34.01 / 23.89); v3 is the one
to compare with.
decision: D1 passes when all four, F1_inst, Acc_inst, F1_img and Acc_img, are above NGDINO-B (72.51 / 57.22 /
57.84 / 42.54) on test, read once for the final model. The paper calls an image-level mismatch an FP, the code an
FN; Acc and F1 come out the same either way.

## 2026-10-17 20:43  D1: RefDrone loader and dev split (#3)
config: `skyground_vla/data/refdrone.py`; dev = `random.Random(0).sample` of 10% of the 6,407 official train images
(641) with all their expressions, listed in `skyground_vla/data/refdrone_dev.txt` (`scripts/refdrone_dev_split.py`).
result: train 11,701 expressions (605 no-target, 18 with more than 40 targets), dev 1,321 (78 no-target), val 1,428,
test 3,432. All 7 val no-target expressions have an empty caption, so val says nothing about "no match"; dev
carries that. Otherwise clean: no missing image, json sizes match the files, no image in two splits.
decision: the official files are used as they are; decisions on val + dev as planned.
notes: ruff's exclude "data" also skipped `skyground_vla/data/`; now anchored to the repo root.
## 2026-10-17 20:45  D1: RefDrone scoring ported (#5)
config: `skyground_vla/metrics/refdrone.py` from refdrone_metric.py and mmdet's bbox_overlaps (refdrone @ 86314ec).
Every predicted box counts (a VLM gives no scores; the original drops boxes scored under 0.7); an unparsed answer
misses every target, or is one FP on a no-target expression.
result: hand-made cases pass (perfect, extra box, missing box, no-target with and without boxes, unparsed, IoU
exactly 0.5, one box against duplicate targets, the four aggregate columns). On 1,500 random scenes on a coarse grid
(duplicates and equal IoUs) the IoU matrix is bit-identical to bbox_overlaps and the TP count equals the original
loop's. Ties are broken by torch.topk as in the original; in those scenes no tie ever changed a TP count.
decision: keep torch.topk for exactness; CI installs CPU torch.

## 2026-10-17 20:58  D1: zero-shot smoke and prompt check (val, 64 samples) (#7)
config: Qwen3.5-4B zero-shot, `prompts.FIND` (a JSON list of {"bbox_2d": ...} or []), 1 MP cap, greedy, 1,024 new
tokens, batch 16.
result: F1_inst 31.07 / Acc_inst 18.39 / F1_img 22.22 / Acc_img 12.50; parse 100%; 12 of 64 answers hit the token
limit; 0.32 samples/s, 862 visual tokens, peak 12.4 GB. Instance TP 119, FP 336, FN 192. The model copies the whole
expression into a "label" key of every box (~20 tokens a box) and some answers sweep a box across the image until
the limit. Two other prompts, one asking for no other keys and one for a one-word category label, gave the same
labels and 34.77 / 21.04 / 24.66 / 14.06 and 31.49 / 18.68 / 19.72 / 10.94 (batch 32, 1.8 s a sample).
decision: keep `FIND` (the simplest; the three differ by noise on 64 samples); batch 32 for zero-shot runs.

## 2026-10-17 20:58  D1: pixel cap probe, rule set before the results (#12)
config: `runs/d1_zs_pixels.sh`: zero-shot on all 1,428 val expressions at a 1 MP and a 2 MP cap, batch 32.
decision rule: 2 MP becomes the training cap only if it beats 1 MP by at least 1.0 point in F1_inst and loses no
more than 1.0 point in F1_img (paired over the same expressions; image-level McNemar reported); otherwise 1 MP,
which halves the visual tokens. Then zero-shot dev at the chosen cap completes the zero-shot baseline.

## 2026-10-17 21:06  D1: first LoRA run, rules set before it starts (#13)
config: thermoground's recipe (LoRA r 16, alpha 32, dropout 0.05 on the 248 LLM linear projections, vision frozen;
lr 1e-4 cosine, 3% warmup, AdamW without weight decay, clip 1.0, 2 epochs, effective batch 16, bf16 autocast with
fp32 LoRA weights, loss on the answer tokens only), plain answers in reading order, "none" for no match. Train
11,683 expressions (the 18 with more than 40 targets dropped); 730 steps an epoch, 1,460 in all; val and dev
evaluated at steps 400, 800, 1,200 and 1,460. Pixel cap from the probe.
rules:
- Smoke test first (`scripts/smoke.sh`): loss must drop, parse above 90% on val and dev.
- Stop at 400 or 800 only for a broken run: parse under 90%, or val F1_inst not above zero-shot val F1_inst at the
  same cap. There is no rival run to be behind yet.
- The run's checkpoint is its last step (1,460); no step is picked by val.
- If all four val columns are at least 2 points above NGDINO-B's test numbers (72.51 / 57.22 / 57.84 / 42.54; the
  margin allows for a val / test shift), this run is D1's final model and test is read once. Otherwise the next
  variant is chosen from its val + dev errors and written here before it runs.
- Dev reported alongside: the four columns and the no-target accuracy (TN out of 78).
notes: thermoground's notebook says "216 LLM linears"; the pattern matches 248 (24 Gated DeltaNet layers x 5, 8
attention layers x 4, 32 MLPs x 3), and r 16 on those 248 gives 32.46M parameters, thermoground's logged 32.5M
trainable. So it trained all 248; 216 was a miscount.

## 2026-10-17 21:39  D1: zero-shot val at 1 MP (probe, first half) (#12)
config: `runs/d1_zs_pixels.sh`, val_px1000000: Qwen3.5-4B zero-shot, `prompts.FIND`, 1 MP cap, batch 32, greedy,
1,024 new tokens; 1,428 expressions.
result: F1_inst 39.99 / Acc_inst 24.99 / F1_img 36.14 / Acc_img 22.06. Parse 100%; 114 answers (8%) hit the token
limit. Instance TP 2,308, FP 4,502, FN 2,426: the main error is extra boxes. Image level: all 7 no-target (empty
caption) expressions got boxes. 0.57 samples/s, 847 visual tokens, 216 new tokens on average, peak 16.4 GB.
notes: below the paper's zero-shot Qwen3-VL-4B (48.68 / 32.31 / 47.78 / 32.28, test, VLMEvalKit prompt); a different
model, prompt and split, so not a like-for-like comparison. 2 MP half running.

## 2026-10-17 22:26  D1: pixel cap probe, 2 MP and decision (#12)
config: `runs/d1_zs_pixels.sh`, val_px2000000, otherwise as the 1 MP half.
result: F1_inst 40.43 / Acc_inst 25.33 / F1_img 36.61 / Acc_img 22.41 (1 MP: 39.99 / 24.99 / 36.14 / 22.06). Parse
100%, 119 at the token limit; 0.51 samples/s, 928 visual tokens, peak 21.6 GB. Paired image-level McNemar: 41
expressions right only at 1 MP, 46 only at 2 MP, p = 0.67.
decision: 1 MP for training, by the rule (+0.44 F1_inst is under the 1.0-point bar).
notes: the rule's reasoning was off on cost: 1,064 of the 1,428 val expressions are on 1-2 MP images, so a 2 MP cap
is close to native resolution and costs ~10% more visual tokens, not twice as many. Native resolution is a
candidate variant if the error analysis (#15) shows small objects are the main failure.

## 2026-10-17 22:33  D1: smoke test of the LoRA training (#13)
config: `scripts/smoke.sh plain`: 64 train samples, batch 2 x accum 8, 30 steps, 1 MP, eval on 64 val and 64 dev.
result: loss 0.696 (steps 1-10), 0.483, 0.338; parse 96.9% val, 100% dev: passes. 5.7 s a step, peak 28.9 GB without
gradient checkpointing; 32,464,896 trainable parameters. Eval took 210 s for 128 samples: two val answers sweep a box
across the image until the 1,024-token limit and hold their batch of 32 there.
decision: in the full run the evals at 400 / 800 / 1,200 use fixed 400-expression subsets of val and dev (batch 64),
enough for the broken-run check; the last step is scored on the full splits with eval.py and the merged adapter, as
deployed, the same path as the zero-shot numbers. The rules of 21:06 are unchanged.

## 2026-10-17 22:36  D1: zero-shot errors broken down (#20)
config: `scripts/breakdown.py` on the 1 MP and 2 MP zero-shot val predictions (#12). Sizes by COCO area thresholds
(32², 96² px): RefDrone's code has no size split, so these are not the paper's Table 7 columns.
result (1 MP; 2 MP within a point everywhere): image accuracy 52.9% on single-target expressions (439) but with 2.0
boxes per target; 12.4% with 2-3 targets (557), 4.6% with 4-6 (284), 1.0% with 7-10 (105), 0 with 11 or more (36).
Wrong answers: 468 with too many boxes, 484 too few, 161 right count but wrong boxes, none unparsed. Target recall
(any box at IoU >= 0.5): small 32.4% of 1,961 targets, medium 58.8% of 2,331, large 73.1% of 442; at 2 MP small
stays at 32.0%.
notes: small objects are 41% of val's targets and the zero-shot model finds a third of them; more pixels did not
change that. Multi-target expressions are where image accuracy collapses. Both are what fine-tuning has to fix.

## 2026-10-18 00:23  D1: dev split redone by video sequence (#22)
config: VisDrone images are frames of video sequences (sequence_frame_d_id.jpg). The image-based dev of 2026-10-17
put 635 of its 641 images in sequences that are also in train; test shares no sequence with train, val 27 of 534
images. New rule: shuffle the 205 train sequences with seed 0, hold out whole sequences in that order until they
cover at least 10% of the train images.
result: dev 30 sequences, 830 images (13%; the last sequence overshoots), 1,811 expressions, 57 no-target; train 175
sequences, 5,577 images, 11,211 expressions (19 with more than 40 targets), 626 no-target.
decision: runs after #13 train and evaluate on the new split. #13 keeps the old one (its train set contains images
of the new dev); its dev numbers carry the caveat, its decisions rest on val as written. A later run compared with
#13 differs from it in 4% of the training expressions as well as in what it tests; noted when it comes up.

## 2026-10-18 11:22  D1: first LoRA run, steps 400 to 1,460 and decision (#13)
config: `runs/d1_lora.sh`, rules of 2026-10-17 21:06; old image-based dev split (#22). Evals at 400 / 800 / 1,200 /
1,460 on fixed 400-expression subsets of val and dev; the last step on the full splits with eval.py, merged adapter.
5.5-5.8 s a step, peak 38.7 GB; final training loss 0.573.
result: val subsets (F1_inst / Acc_inst / F1_img / Acc_img): step 400 47.52 / 31.27 / 36.29 / 22.75, step 800 48.99 /
32.54 / 35.95 / 22.50, step 1,200 49.56 / 33.04 / 37.96 / 24.00, step 1,460 48.92 / 32.48 / 38.95 / 24.75. Final, full
val: 50.42 / 33.77 / 40.07 / 25.42 (zero-shot 39.99 / 24.99 / 36.14 / 22.06); image-level McNemar 59 vs 107, p =
0.0002. Parse 98.6%, 20 answers at the token limit, all 7 no-target answered "none", 0.84 samples/s at batch 64.
Old dev (optimistic): 66.54 / 50.34 / 56.10 / 41.48, no-target 54 of 78. Breakdown (val): target recall small 31.7%
of 1,961 (zero-shot 32.4%), medium 61.0% (58.8%), large 78.5% (73.1%); image accuracy 53.5% on single-target
expressions, 19.4% at 2-3 targets, 4.6% at 4-6, 0 above.
decision: not D1's final model (the rule needed all four val columns 2 points above NGDINO-B; they are 17 to 23
points below). Fine-tuning the LLM side cleaned up the answers and the counting but left small-object recall where
zero-shot had it. The next variant comes from the resolution probe (#15), rule set there before its results.

## 2026-10-18 12:05  D1: resolution probe and the next variant (#15)
config: `runs/d1_scale_probe.sh`: the #13 final adapter and zero-shot on the fixed 400-expression val subset, with
every image upscaled 2x per side before the processor (6 MP cap, 3,699 visual tokens against ~940); the 1x side is
the same expressions from the full-val runs. Rule set in #15 before the results: a gain of 5 points or more in
small-object recall at 2x for either model means the next variant trains at 2x; otherwise vision-encoder LoRA at 1x.
The 1 MP vs 2 MP probe (#12) had not tested this: most images are ~1.1 MP, so its 2 MP cap barely changed them.
result: fine-tuned, 1x -> 2x: small recall 28.6% -> 37.3%, medium 61.9% -> 64.7%, large 74.8% -> 76.3%; F1_inst
50.04 -> 54.25, Acc_inst 33.47 -> 37.32, F1_img and Acc_img unchanged (38.62, 24.50; McNemar 14 / 14). Zero-shot,
1x -> 2x: small 32.1% -> 38.5%, medium 59.8% -> 63.4%, large 68.1% -> 74.8%; F1_inst 40.35 -> 46.27, image level
35.39 -> 35.05 / 21.50 -> 21.25 (McNemar 12 / 11). Speed at 2x, batch 16: 0.48 samples/s fine-tuned, 0.24 zero-shot.
decision: the next variant trains on 2x-upscaled input (#27). Resolution limits small objects, but in both models
the extra small boxes found did not complete whole multi-target answers: the image-level gap may need more than 2x.

## 2026-10-18 12:36  D1: smoke test of the 2x run (#27)
config: `scripts/smoke.sh 2x --scale 2 --max-pixels 6000000 --batch-size 2 --grad-accum 8 --grad-ckpt
--eval-batch-size 16` on the sequence-based dev split.
result: loss 0.591 (steps 1-10), 0.419, 0.304; parse 96.9% on val and dev: passes. 43-46 s a step against 5.6 s at
1x (~4x the visual tokens plus checkpointing), peak 15.9 GB; the GPU is at 100% and full power, data loading is not
the limit.
decision: full run started at 12:36 by the GPU queue; ~17.5 h of training and ~3.5 h of evals. The step-800 rule
of #27 can stop it after ~10 h.

## 2026-10-24 13:32  D1: limited by the owner; how it ends (#27, #17)
config: the VM was hibernated 2026-10-18 ~20:10 with #27 at step ~520; resumed 2026-10-24 13:09 from the step-400
checkpoint. The owner judged RefDrone too hard to chase further (tiny objects, multi-target answers; NGDINO-B is a
dense detector) and limited D1.
decision: #27 stops right after its step-600 checkpoint (~15:50). Rules set now, before the results, and run
unattended by `data/tmp/queue_d1_end.sh`: step 600 scored on the full val at 2x; D1's final model is whichever of
#13 (step 1,460, 1x) and #27 step 600 (2x) has the higher full-val F1_inst; test is read once, for that model only
(#17); then #27 step 600 on the full dev at 2x and zero-shot dev (#14). No vision-encoder run. D2 next.
notes: step 600 is mid-schedule (learning rate at ~56% of peak), so it understates what 2x training would reach; it
also differs from #13 in training set (sequence-based dev split) and steps.

## 2026-10-24 14:08  D2: DroneVehicle prepared (#34)
config: `scripts/prepare_dronevehicle.py` over the three archives of the HF mirror. train.zip matches its published
SHA-256 but 37 pairs fail their CRC or are missing, so the damage is in the source; re-downloading cannot fix it and
the official Baidu link needs a login. Scenes: the folder field is unreliable (`B`, `image`, `modalA`), so the
official splits were checked by content instead: correlation of 32 x 26 infrared thumbnails, nearest train image.
result: only 0.6% of test and 1.0% of val images have a train image above 0.95 (train to other train: 4.3%), so the
official splits already separate scenes; those 57 test and 15 val pairs are dropped. 28,330 pairs kept: train 17,953,
val 1,454, test 8,923. RGB and infrared boxes line up within a few pixels (median offset 0; 90% within ~5 px);
infrared cars median ~47 x 51 px. Illumination from the mean grey level of the cropped RGB image, groups fixed before
any model result: night < 40, lit night 40-100, day >= 100; train 5,147 / 5,093 / 7,713, val 401 / 446 / 607, test
2,753 / 3,035 / 3,135. In 1,219 train pairs the RGB labels hold under half of the infrared objects (dark scenes).
decision: D2 keeps DroneVehicle's official splits minus the near-duplicates; targets come from the infrared labels,
one box set for both images; pairs with a point-only or unnamed object (24 train, 13 test) get no expressions.

## 2026-10-24 14:12  D2: DVRef generated (#35)
config: `skyground_vla/data/dvref.py`, `scripts/make_dvref.py`; design in #35 and docs/decisions/0004-dvref.md.
Regions are image halves and quadrants (a 3 x 3 grid made "on the left" mean only the middle-left cell). Margins: 5%
of the image around a half line, 10 px for extremes, 1.25x for size and for the closest object; "smallest" skipped
when the winner touches the image edge. Two expressions per pair of different types, a no-target one for 10% of
pairs, seeded per pair; pairs with a point-only or unnamed object get none.
result: train 33,664 (extreme 12,455, all 7,315, region 5,503, unique 4,297, relation 2,297, none 1,797), val 2,787,
test 16,513; night 27-29% per split. A visual spot check of six val expressions found them all correct; extremes
sometimes pick a vehicle cut by the image edge (correct, but harder).

## 2026-10-24 14:20  D2: baselines and the pass test, rules set before any result (#38, #40)
config: zero-shot (`runs/d2_zs.sh`): Qwen3.5-4B, JSON answers, DVRef val (2,787), RGB only vs RGB + thermal (two
images, boxes on the RGB image); no decision rides on it. Fine-tuning (`runs/d2_lora_rgb.sh`, `runs/d2_lora_rgbt.sh`):
#13's recipe on DVRef train (33,664), effective batch 16 as 4 x 4, 2 epochs (4,208 steps), the two runs differing
only in the input; smoke test first; evals every 400 steps on a fixed 400-expression val subset; a run is stopped
only if broken (parse under 90%, or val F1_inst not above its input's zero-shot value); its model is its last step.
decision rule: D2 passes when, on the 701 val night expressions, RGB + thermal beats RGB only in image-level
accuracy by at least 1 point with a paired exact McNemar p < 0.05; then test is read once for both and the night
comparison reported on test. Lit night and day reported without a gate.

## 2026-10-24 14:30  D2: hand check of 200 DVRef expressions, and a size fix (#36, #47)
config: 200 expressions drawn with seed 36 across all splits, 67 night / 67 lit night / 66 day, each drawn on both
images with its targets (red), the other labelled vehicles of its class (blue) and, for relations, the landmark
(green); judged by eye against what is visible.
result: 177 correct (88.5%); 20 limited by DroneVehicle's labels (10%): partly visible vehicles at the image edge
left unlabelled, the dataset's truck / freight car and van / car split disagreeing with how a person names the
vehicle, and two mislabels (a bus labelled car, a long truck labelled van); 3 generator flaws (1.5%): every "the
largest car" in the sample picked a diagonally parked car, because size came from the axis-aligned box.
decision: size now uses the oriented polygon's area, and a size winner touching the image edge is skipped (#47);
the three flawed pairs no longer get a "largest" expression (their top cars are within 1.25x by true area).
Regenerated: train 33,647, val 2,785 (night still 701), test 16,503. The label limits stay: they touch every model
alike, so they do not bias the RGB vs RGB + thermal comparison.

## 2026-10-24 18:20  Plan: stages D7 and D8, fundamental requirements, later development
decision (owner): two stages added after D5, both parts of the same system, each starting with its scenario suite,
then research, then design: D7 GPS-denied flight (GPS or the link lost for any reason; volcanoes, canyons, nuclear
sites) and D8 a shared 3D semantic map (a scanning drone maps and labels the area; later drones localize, plan and
search with it; a relay drone where the link cannot reach). Fundamental: from D3 on, every answer carries a confidence
and the operator is asked below a threshold; every stage reports its final model's speed next to its accuracy. Later
development, tracked in its own milestone and not scheduled: zoom on demand for tiny objects (#51), FP8 / TensorRT in
the deployment repo (#52), a learned thermal token budget (#53), more sensors (#54), swarm behaviour beyond the shared
map (#55). People as a target class: not planned. The roadmap is now in docs/roadmap.md.

## 2026-10-24 20:28  D1: final model and its test read (#27, #17)
config: owner's limit: #27 (2x input) stopped after its step-600 checkpoint; by the rule set before, D1's final model
is the better of #13 and #27@600 by full-val F1_inst. Test read once for it (`data/tmp/queue_d1_end.sh`).
result: full val (F1_inst / Acc_inst / F1_img / Acc_img): #13 50.42 / 33.77 / 40.07 / 25.42, #27@600 52.36 / 35.53 /
38.52 / 24.23 (image-level McNemar 73 vs 56, p = 0.16; small-object recall 39.8% vs 31.7%) -> #27@600 is final.
Test (3,432): 71.72 / 56.17 / 59.71 / 44.09 against NGDINO-B's 72.51 / 57.22 / 57.84 / 42.54. Bootstrap 95%
intervals 70.49-73.02 / 54.69-57.79 / 57.93-61.36 / 42.34-45.66: NGDINO-B inside ours on three columns, below ours on
F1_img. Parse 98.7%, 44 answers at the token limit, no-target 91 of 156, small-object recall 59.6%; 0.33 samples/s
at batch 16 (2x input, 4,609 visual tokens), peak 28.1 GB.
decision: D1's pass rule (all four above NGDINO-B) is not met: two columns above (F1_img significantly), two within a
point and inside the interval. Reported as on par with the best published model and ahead on image-level F1, from a
model stopped at 43% of its schedule. Val underestimated test by about 19 points F1_inst (small-object recall 39.8% on
val, 59.6% on test): RefDrone's val scenes are harder than its test scenes, so val gaps overstate test gaps.

## 2026-10-24 21:12  D1 closed; finishing the 2x run postponed (#58)
decision (owner): D1 closes with the test result of 20:28 (two columns above NGDINO-B, two within a point). Finishing
#27's schedule (step 600 to 1,400, ~11 GPU-hours, then val and one more test read as a new final model) would likely
put all four above; postponed to later development (#58). runs/d1_lora_2x/last is kept for the resume. Left in D1:
the zero-shot dev baseline (#14, queued), the final model's speed (#16) and the guide page (#18).

## 2026-10-24 21:19  Paused by the owner
config: the owner stopped for a few days. All GPU jobs stopped cleanly: the D1 dev evaluation at 2x was cut (low
value, dev is optimistic) and the D2 runs had not started. Resume order in docs/status.md.

## 2026-11-10 15:03  Resumed; D1 speed measurement set up (#16)
config: the owner resumed the work. Queue: D2 zero-shot (#38), D2 LoRA smoke + RGB and RGB + thermal runs (#40),
then the two D1 dev evaluations the pause cut (final model at 2x, zero-shot; #14), then the D1 speed runs.
Speed (`skyground_vla/speed.py`, ported in idea from thermoground v1.0-phase1, thermoground/latency.py): batch 1,
adapter merged into bf16, 200 val questions (seed 0) after 5 warm-up ones, timed by stage (image loading,
preprocessing, vision tower, prefill, decoding); medians and p90s, peak GPU memory. Same tool for every stage's final
model. For D1: the final model (#27 at step 600, 2x, 6 MP cap) and #13 (1x, 1 MP) for the cost of the upscaling
(`runs/d1_speed.sh`). FP8 / TensorRT stays with #52.

## 2026-11-10 20:53  D2: zero-shot baselines (#38)
config: Qwen3.5-4B zero-shot on DVRef val (2,785), JSON answers, batch 32; RGB only vs RGB + thermal (two images,
boxes on the RGB image). `runs/d2_zs.sh`.
result (F1_inst / Acc_inst / F1_img / Acc_img): RGB 59.27 / 42.11 / 51.70 / 34.87; RGB + thermal 54.78 / 37.72 /
52.61 / 35.69 (parse 96.1%). Acc_img by illumination, RGB vs RGB + thermal: day 41.15 vs 42.39 (McNemar 56 / 71, p
0.21), lit night 40.86 vs 40.64 (p 0.91), night 16.55 vs 17.97 (11 / 21, p 0.11).
decision: none rides on it (set before the run). Floors for #40's stop rule: RGB 59.27, RGB + thermal 54.78 F1_inst.
notes: the untrained model does not use the thermal image. With two images at night it answers 91 of 701 in prose
("There is no object belonging to the provided categories: ...") instead of JSON, counted as wrong. Neither input
answers [] for the 151 no-target expressions. Two images: 0.73 vs 1.24 questions/s at batch 32.

## 2026-11-10 20:55  D2: RGB-only LoRA (#40, run A)
config: #13's recipe on DVRef train (33,647 after #47), RGB only, batch 4 x 4, 4,206 steps, evals every 400 on a fixed
400-expression val subset. `runs/d2_lora_rgb.sh`. 2.23 s/step, peak 29.1 GB, 3.8 h with evals.
result: subset F1_inst 66.4 at step 400, ~70 from step 1,600 on (plateau). Final model (step 4,206) on full val:
69.62 / 53.96 / 68.98 / 54.47; Acc_img day 65.75, lit night 60.84, night 27.10 (zero-shot 16.55; McNemar 34 / 108, p
4e-10). No-target expressions answered "none" 70.9% of the time (zero-shot 0%).
decision: run A is the RGB side of the pass test; run B (RGB + thermal) started 20:32 UTC after a passing smoke test.
notes: night is the weak group by far (27 vs 66 day), so there is room for the thermal image to help.

## 2026-11-10 21:04  Research scan: related work since D0
config: papers and repositories from 2025-2026 on aerial grounding, RGB + thermal with language, and language-driven
drones, checked against the plan.
result:
- Drone-PUR (arXiv 2610.40801, 29 Oct 2026, Tianjin University) has a joint RGB + thermal grounding task on drone
  images (MMR-G), sources including DroneVehicle; open-ended Acc@0.5: Gemini-3.5-flash 56.98, UAV-PUR-8B 53.18,
  UAV-PUR-4B 46.74, Qwen3-VL-4B 23.20; data "coming soon". D0's "no aerial RGB-thermal grounding benchmark exists"
  no longer holds. DVRef still differs: several targets per sentence, no-target answers, illumination groups,
  scene-separated splits, a controlled RGB vs RGB + thermal comparison.
- DVGBench (arXiv 2601.00998, ISPRS JPRS 2026): test set (873) and evaluation code released; best implicit-query
  Acc@0.5 52.05 (DroneVG-R1-7B).
- RefDrone: no published result above NGDINO-B (RefAerial and OTA-Det do not report it).
- DroneCATS benchmark code still unreleased (README checked 2026-11-10).
decision: none; proposals (DVGBench eval of the D1 model, target geolocation in D3 / D5, evaluating the D2 model on
Drone-PUR once released) go to the owner.

## 2026-11-10 22:00  D2: thermoground's S2 on DVRef, set up (#39)
config: thermoground v1.0-phase1's S2 adapter (RGB + thermal as two images, trained on ground-level RGBT-GroundBench,
step 3324) scored on DVRef val (2,785) without further training, with its own prompt and one-box JSON answer (ported
as the `thermoground` answer format from thermoground v1.0-phase1, thermoground/prompts.py). `runs/d2_tg.sh`.
decision rule: none rides on it; it is the transfer baseline next to zero-shot and the D2 LoRA runs. The fast model
(m2_efficient) is left out: it needs a separate 250k-pixel cap for the thermal image that the eval path does not have,
and S2 already answers how far phase 1 transfers. S2 answers one box per sentence, so expressions with several
targets cannot be fully right; the score is reported overall, per illumination and per expression type.

## 2026-11-11 02:33  D2: RGB + thermal LoRA; the night gate passes on val (#40, run B)
config: run A's recipe and steps, RGB + thermal as two images (boxes on the RGB image). `runs/d2_lora_rgbt.sh`. 4.1
s/step, peak 39.8 GB, 5.7 h of training plus evals; final train loss ~0.58 (run A ~0.71).
result: subset F1_inst 79.6 at step 400, 82-83 from step 1,200 on. Final model (step 4,206) on full val: 83.83 / 72.54
/ 79.44 / 67.22. Acc_img vs run A: day 70.91 vs 65.75 (McNemar 53 / 115, p 2e-6), lit night 69.58 vs 60.84 (45 / 122,
p 2e-9), night 57.92 vs 27.10 (23 / 239, p 2e-46); all 121 / 476, p 1e-50.
decision: D2 passes on val (rule: night Acc_img gain at least 1 point, p < 0.05). Test is read once for both models
by `runs/d2_final.sh`, queued after #39's eval.
notes: at night the RGB model mostly guesses (711 TP, 1,234 FP, 1,003 FN; with thermal 1,319 / 394 / 395). The boxes
are DroneVehicle's infrared labels; checked against its separate RGB labels on val, matched pairs have a median
centre offset of 0 px and median IoU 0.92-1.0 per group (about 4% under 0.5), so no box offset favours run B. What
differs is which vehicles are labelled: at night 1,934 of the 8,942 infrared-labelled vehicles have no RGB label.
Part of the gain, day included, is vehicles that are hard or impossible to see in RGB, the case thermal is for.
No-target expressions: "none" 71.5% vs 70.9% (p 1.0).

## 2026-11-11 06:21  D1: final model and zero-shot on dev (#14)
config: the sequence-based dev split (#22: 1,811 expressions, 57 no-target). Zero-shot at 1 MP, batch 32
(`runs/d1_zs_dev.sh`); D1's final model (#27 at step 600, 2x upscaled, 6 MP cap, batch 16), rerun after the
2026-10-24 pause cut it short.
result: zero-shot 50.77 / 34.02 / 43.07 / 27.44, final 67.51 / 51.14 / 54.72 / 38.87; image-level McNemar 82 / 289, p
4e-28. No-target answered "none": 0 of 57 zero-shot (3.2 boxes each), 35 of 57 final. Acc_img by target count,
zero-shot -> final: 1 target 69.2 -> 70.0, 2-3 19.8 -> 41.0, 4-6 4.8 -> 16.2, 7-10 1.1 -> 6.6, 11+ 0 -> 0. Target
recall small 26.9 -> 39.8%, medium 56.2 -> 71.6%, large 72.5 -> 83.5%.
decision: none rides on it; the zero-shot baseline is complete (#14 closed). #13's dev score is on the old image-based
dev and is not comparable.

## 2026-11-11 06:21  D1: speed of the final model (#16)
config: `runs/d1_speed.sh`: `speed.py`, batch 1, adapter merged, bf16, L40, 200 val questions (seed 0) after 5
warm-up ones; HF generate with the flash-linear-attention and causal-conv1d kernels.
result (median ms, p90 in brackets): final (2x, 4,080 visual tokens) total 3,001 (9,274): load 64, preprocess 71,
vision 337, prefill 368, decode 2,209 (8,434); #13 (1 MP, 943 visual tokens) total 1,595 (6,597), decode 1,449. Decode
~45 ms per new token for both; median answers 50 and 33 tokens; peak 9.9 and 8.8 GB.
decision: these are D1's reference bf16 numbers (#16 closed). FP8 and TensorRT-LLM belong to #52 (Later development).
notes: decoding is 86% of the time for the final model, so latency follows the number of boxes in the answer; the 2x
input costs ~585 ms more in vision + prefill and gives longer answers, 1.9x slower end to end.

## 2026-11-11 06:21  D2: thermoground's S2 on DVRef (#39)
config: as set up on 2026-11-10 22:00; `runs/d2_tg.sh`.
result: full val 39.17 / 24.36 / 49.09 / 32.53, parse 100%; one box in 2,731 of 2,785 answers. On the 1,688
single-target expressions, Acc_img zero-shot RGB + thermal / S2 / D2 LoRA RGB + thermal: day 54.99 / 55.40 / 77.70,
lit night 56.36 / 59.49 / 77.69, night 24.44 / 40.36 / 67.94. S2 vs zero-shot at night: McNemar 24 / 95, p 4e-11;
day p 0.88, lit night p 0.18.
decision: none rides on it (#39 closed).
notes: what transfers from phase 1 is reading the thermal image, which the untrained model does not do (#38); the
ground-level training gives nothing in daylight from above, and relation sentences get worse (27.6 vs 31.3). The
aerial task needs its own training: the D2 LoRA is 22-28 points above S2 on single-target expressions in every group.

## 2026-11-11 10:19  D2: test read and speed; D2 passes (#40)
config: `runs/d2_final.sh` after the val pass: test (16,503 expressions on 8,774 images, night 4,790 on 2,651) read
once for both final models (step 4,206 of each run), batch 32; then `speed.py` for both (batch 1, merged, bf16).
result (F1_inst / Acc_inst / F1_img / Acc_img): RGB 68.55 / 52.72 / 67.66 / 53.03, RGB + thermal 82.00 / 69.88 / 77.26 /
64.32; McNemar 792 / 2,655, p 8e-233. Acc_img RGB vs RGB + thermal: day 64.70 vs 68.83 (p 1e-18), lit night 60.67 vs
67.16 (p 6e-33), night 29.35 vs 55.30 (209 / 1,452, p 6e-229; 95% bootstrap interval of the gain over night images
24.4-27.6). Speed, median (p90) ms: RGB 772 (6,117), RGB + thermal 777 (5,957); decode ~44 ms per new token, 16 new
tokens median; peak 8.6 / 8.7 GB.
decision: D2 passes on test by the rule of 2026-10-24. D2's final model is `runs/d2_lora_rgbt/step-4206`.
notes: test agrees with val within 3 points on every overall column of both models. The thermal image costs ~5 ms at
batch 1 (640 x 512 images; decoding is 85% of the time). All reference numbers are collected in docs/results.md.

## 2026-11-11 16:10  Run outputs moved to the data volume (#70)
config: the root disk had 3.7 GB free (floor 20 GB): run outputs lived in `runs/<name>/` on it, and the two D2 LoRA
runs added 6.2 GB of checkpoints. The 18 output folders (11 GB) were copied to `data/runs/<name>/` with rsync, compared
with `diff -r`, removed from the root disk and replaced by links `runs/<name>` -> `../data/runs/<name>`.
result: root disk 14 GB free, volume 106 GB free. Every path in the run scripts, notebook and docs/results.md still
resolves.
decision: run outputs live on the volume from now on; `scripts/smoke.sh` and new run scripts create
`data/runs/<name>` and the link before writing. The rest of the root disk (uv and Hugging Face caches, thermoground,
dronevlm) is outside this repo.

## 2026-11-11 16:31  D3 data: M3OT instead of VTUAV (#72, #73)
config: the plan's candidate VTUAV checked first: about 576 GB in 38 Google Drive zips (volume: 106 GB free), no
licence stated anywhere, every file blocked by Drive's download quota, and only the tracked target labelled. M3OT
(Scientific Data 2025, figshare, CC BY 4.0, 10.7 GB) downloaded and inspected instead.
result: 9 scenes x 2 drones = 18 sequences, 10 fps, RGB and infrared 640 x 512, every vehicle labelled in every frame
with a track ID, median box about 13 x 13 px, RGB-infrared offset 6-16 px. Light (by eye): day 01 03 04 05 09, dusk
06 07 08, night 02. Queries from DVRef's generator with the one class "vehicle" (its `candidates()` now takes the
class list; DVRef regenerated byte-identical), one start frame per second, targets labelled for 5 s after it:
train 859, val 111 (dusk), test 65 (day); mostly extremes (topmost / bottommost along the roads).
decision: D3 uses M3OT; VTUAV deferred. Limits to report with D3's numbers: one night scene, tiny vehicles, one class,
small val and test (34 and 16 targets), so confidence intervals go with every number.
notes: a stride of 2 s gave only 57 val queries. Next: the lock probe (#74).

## 2026-11-11 16:41  D3 lock probe: the D2 models on M3OT (#74)
config: `runs/d3_lock_probe.sh`, eval only, plain answers for the D2 adapters, JSON for the base model, batch 32.
result (F1_inst / Acc_inst / F1_img / Acc_img), val 111 (dusk): base RGB 32.58 / 19.46 / 48.98 / 32.43; D2 RGB
18.18 / 10.45 / 30.77 / 18.92; D2 RGB + thermal 9.09 / 5.21 / 16.67 / 9.91. Train scenes (859): D2 RGB Acc_img 42.26
(day 45.42, dusk 42.33, night 32.03), D2 RGB + thermal 15.37 (14.26 / 21.86 / 9.80). Nearest labelled vehicle to the
answer's centre is the target: val 58 / 58 / 74 of 110; train 603 / 629 of 811 (D2 RGB / RGB + thermal).
decision: Acc_img 9.91 < 80, so an M3OT LoRA is trained (#83), by the rule set before the run.
notes: at 100-120 m a vehicle is ~11 px and the D2 boxes are a few pixels too loose for IoU 0.5. The D2 thermal model
boxes the vehicle where the infrared image shows it (centre 2.2 px from the infrared box, 10.7 px from the RGB box;
412 of 507), because DroneVehicle's pairs line up and M3OT's are 6-16 px apart. Greedy answers depend on the batch:
the same 32 questions in a different batch changed 7 answers, so comparisons stay on full splits at one batch size.

## 2026-11-11 17:04  D3 LoRA on M3OT: RGB + thermal and RGB (#83)
config: `runs/d3_lora.sh`. #13's recipe on M3OT's 859 train queries, starting from the D2 final adapter of the same
input (`train.py --init-adapter`, #82), effective batch 16, 2 epochs = 106 steps at 3.5 s (RGB + thermal) / 2.2 s
(RGB), full val every 20 steps; final checkpoint = last step (rule set before the runs).
result: smoke loss 0.98 -> 0.32 and 0.89 -> 0.34, parse 100%. Val Acc_img during training, RGB + thermal: 38.74,
43.24, 39.64, 45.95, 45.95, 45.95; RGB: 38.74, 36.04, 36.94, 41.44, 37.84, 38.74. Final (merged, eval.py):
RGB + thermal 43.64 / 28.32 / 60.76 / 44.14, RGB 38.18 / 24.02 / 55.26 / 38.74. RGB + thermal vs the D2 RGB + thermal
model: McNemar 6 / 44, p 3e-8; right locks (one box, centre inside the target's box) 40 -> 57 of 110 (p 0.006).
decision: the rule is met; `runs/d3_lora_rgbt/step-106` is D3's grounding model.
notes: 859 queries are few; val (111, dusk) moves by 2-5 points between evals. The model's token confidence ranks
its answers barely better than chance (#75: AURC 54.1 for the mean, ~55.9 for a random order; the 95%-right
threshold answers 0.9%). Exploratory, after seeing val: the confidence of the x1 / y1 tokens alone ranked better
(AURC ~40 vs ~48 random on right locks); reported on test next to the pre-registered one, not used to decide.

## 2026-11-11 17:18  M3OT: targets at the image border dropped (#88)
config: found while rendering a val clip: in val (scene 08) 21 of 110 target queries start with the target touching
the image border, 17 of them with a label frozen at the edge for all 5 s (no vehicle under it). They made 12 of SAM
2.1 tiny's 14 val failures when seeded with the true box. Train had 9 such targets (none frozen), test 1.
result: a target must not touch the image border at its start frame; queries are filtered after sampling, so ids are
stable and earlier predictions are rescored by id. Queries: train 850, val 90, test 64.
decision: the tracker probe (#76) is rerun on the corrected val and its rule applied again; earlier val numbers are
restated on the corrected set. The D3 LoRAs keep their training (9 of 859 train queries were border targets).

## 2026-11-11 19:17  D3 on the corrected val: tracker, find and track, speed (#76, #77, #79, #91)
config: everything restated on the corrected val (#88: 90 queries, 89 with a target, scene 08, dusk). Tracker probe
`runs/d3_tracker.sh` (seeded with the true box, followed 5 s), then `runs/d3_find_track.sh`: the tracker picked by
#76's rule, seeded with each model's start-frame answer, the operator threshold chosen on val (#75), the D2 models
also on the train scenes by light, and speed at batch 1.
result: Acc_img (eval.py) base RGB 37.78, D2 RGB 21.11, D2 RGB + thermal 10.00, D3 RGB 47.78, D3 RGB + thermal
53.33 (vs D2 RGB + thermal: McNemar 4 / 43, p 3e-9; vs D3 RGB: 6 / 11, p 0.33). Tracker, survived 5 s, val / train
scenes (87 / 724 episodes): SAM 2.1 tiny 97.70 / 98.90 (23.9 ms / frame), small 94.25 / 99.17, CSRT 96.55 / 96.41
(15.7 ms, CPU); night (train) 96.75 / 98.37 / 95.12. Find and track, always answering, tracked 5 s of 89: D3 RGB +
thermal 61.80 (right lock 62.92), D3 RGB 61.80 (8 / 8, p 1.0), D2 RGB + thermal 34.83, D2 RGB 39.33. Confidence
(mean token log-probability, smaller AURC than the minimum): AURC 27.27 (RGB + thermal) and 33.10 (RGB); right at 50%
coverage 71.11 and 68.89. 95%-right threshold: 0.7048 and 0.7207, answering alone 6.74% and 2.25% of the time. D2 on
the train scenes, tracked (RGB + thermal / RGB): day 26.29 / 55.60, dusk 31.12 / 55.10, night 12.68 / 42.25. Speed
(merged, batch 1, 90 val questions): RGB + thermal 785 ms median (decode 653 ms for 16 tokens), 8.7 GB peak.
decision: SAM 2.1 tiny stays the tracker. D3 RGB + thermal with the mean confidence at 0.7048 is the system read on
test (#93); RGB only runs next to it for the paired comparison.
notes: the end-to-end loss is the start-frame answer, not the tracker: 61.80 of 62.92 right locks survive 5 s. The
D2 thermal model's low numbers on the train scenes are the infrared offset (#74). Diagnostic chosen after seeing them
(decides nothing): counting a lock inside either the RGB or the infrared box, D2 RGB + thermal finds the vehicle more
often than RGB only, 61.7 vs 55.4 (102 / 51, p 5e-5; night 50.0 vs 44.4, p 0.27). The 95% target is far above what
these 13 px vehicles at dusk allow, so the system mostly asks; the test also reports the risk-coverage figures. speed
crashed on `--limit 100` > 90 val queries (#91, fixed in #92).

## 2026-11-11 19:31  D3 test, read once; D3 passes (#77, #78, #79)
config: `runs/d3_test.sh` (#93): M3OT test (scene 03, day; 53 target queries, 11 no-target), the M3OT LoRAs
(`runs/d3_lora_rgbt/step-106`, RGB only next to it), SAM 2.1 tiny, each model's val confidence and threshold (mean;
0.7048 RGB + thermal, 0.7207 RGB), and the tracker seeded with the true box. Test not read before.
result: grounding RGB + thermal 96.23 / 93.94 / 98.08 / 96.88, RGB 92.45 / 88.24 / 96.08 / 93.75. Always
answering, tracked 5 s: 96.23 and 92.45 (2 / 0, p 0.5); every right lock survived; true-box seeding 100.00 (42
episodes). At the val threshold: 71.70% of targets asked, 15 answered alone (14 right), all 11 no-target queries
answered "none": 26 of 64 answered alone, 25 right (96.2%). AURC on test: mean 2.85, min 0.65, x1 / y1 0.41
(random 3.12); RGB only 3.57 / 1.64 / 0.60 (random 6.25). Time to lock: 785 ms per question (batch 1, merged) plus
23-27 ms per tracker frame, about 0.81 s.
decision: D3 passes by its criterion (time to lock, track survival and confidence measured, a video for the guide
page): the guide has a D3 section with five clips (#78). Tag `d3-m3ot`. D3's system: the M3OT LoRA RGB + thermal,
SAM 2.1 tiny, mean confidence at 0.7048.
notes: test is far easier than val (median 3 vehicles in view vs 13.5, targets 21.4 px vs 12.6 px; measured after
reading test, changes nothing). With 2 errors in 64, test cannot rank the confidences; the ranking evidence is val.
Both test errors are "the largest vehicle". Val's threshold answers alone only 8% on the busy dusk road and 41% on
the easy day road where 97% of the answers are right: a per-scene or adaptive threshold is a D5 question. Thermal
neither helps nor hurts the M3OT LoRA on these day / dusk scenes; M3OT's only night scene is in train.

## 2026-11-11 20:21  D4a: AirSim headless on the VM (#97)
config: the plan's first choice for D4a, DroneCATS's AirSim setup, is not released (github.com/naver-ai/DroneCATS:
project page only, "Code" unchecked, last push 2026-10-17). Colosseum, the AirSim fork, is archived without
binaries. Microsoft's AirSim v1.8.1 (MIT, 2022) ships prebuilt Linux worlds: Blocks (0.14 GB) and AirSimNH (2.1 GB)
downloaded to `data/sim/airsim-1.8.1`. Owner, asked whether Isaac Sim + PX4 should come first: AirSim first, as
planned, to keep DroneCATS's simulator for comparable numbers; Isaac Sim + PX4 next (#101).
result: both worlds run headless on the L40 with `-RenderOffScreen` once `libvulkan1` is installed (apt): API up in
about 30 s, take-off and climb to 40 m in 8 s. AirSimNH from 40 m looks down on a crossroads with houses, trees and
cars. RGB + infrared frame pairs at 640 x 512 through the Python client: 17 per s (54 per s at the default 256 x 144).
The infrared view is uniform grey per object until heat values are set (#99).
decision: `scripts/airsim.sh <world>` starts a world headless with `scripts/airsim_settings.json` (cameras at
640 x 512, 90 degrees). The client (`airsim` 1.8.1, which pins tornado 4.5.3 and msgpack 0.5.6) goes into the main
environment from `requirements-sim.txt`, without its OpenCV dependency, which would clash with the headless build;
the 74 unit tests still pass.
notes: Unreal writes a 28 KB engine config to `~/.config/Epic` even with `-userdir`; the project's own Unreal files
stay in `data/sim/userdir`. Next: the `sim/` module (#98) and the synthetic thermal camera (#99).

## 2026-11-11 20:55  D4a: scripted flight with the model in the loop; D4a passes (#98, #99, #100)
config: `sim/airsim.py` (#98: connect, take off, frames by view, pose) and a synthetic thermal camera (#99: AirSim's
infrared view draws segmentation IDs as grey levels; IDs set by object name, cars hottest; not physics, labelled
"synthetic thermal" everywhere). `runs/d4_flight.sh` (`scripts/d4_flight.py`, commit b4e3db9, run from its worktree
with PYTHONPATH set because CI kept #102-#104 queued): AirSimNH headless, take off to 60 m; phase 1, 10 s of free
running while capturing RGB + synthetic thermal pairs; phase 2, fly north at 3 m/s for 60 simulated s, a pair every
0.1 s into the video, and once per simulated second the simulator paused while the D3 model answers a sentence that
DVRef's generator writes from the cars' boxes (found in the synthetic thermal frame, one grey level). RGB + synthetic
thermal and RGB only, each on its own flight.
result: phase 1 at 24.1 / 22.3 pairs per s and 1.000 sim s per wall s; flight 0.999 without the pauses, 0.45 / 0.49
with them; model 1.12 / 0.96 s per answer in the loop (median); right lock 80.0 / 83.3% of 60 (exploratory, not
paired: frames are captured at slightly different moments, so the sentences differ; the cars are parked). 9.3 cars in view per question, 142 m flown at 60.0-60.3 m.
decision: D4a passes by the rule fixed in #100 (real time headless, frames reach the model, recorded). Next: D4b,
Isaac Sim + Pegasus + PX4 (#101), which needs the owner's acceptance of NVIDIA's licence.
notes: trained only on real M3OT video, the D3 model transfers to the simulated suburb without simulator training
(80% vs 63% on M3OT val; easier scenes: larger cars at 60 m, daylight, 9 in view). Some wrong locks are ground-truth
artefacts: the synthetic thermal mask includes cars seen through gaps in tree crowns that RGB barely shows; D5's
ground truth should come from object poses. Answering every simulated second in real time would need the model under
about 0.9 s including capture; D5 answers asynchronously while the tracker follows.

## 2026-11-12 00:37  D4b: Isaac Sim + PX4 over a car park, model in the loop (#101)
config: Isaac Sim 5.1.0 (pip, `data/venv-isaac`), Pegasus 5.1.0, PX4 1.14.3 SITL (lockstep), headless on the L40;
the owner accepted NVIDIA's licence. Scene: Pegasus's flat plane with Isaac's Rivermark car park referenced on top
for its looks (physics stripped), 14 NVIDIA vehicle models parked by `scripts/d4b_scene.py` (seed 0, ground from
ray casts). `runs/d4b_flight.sh`: PX4 arms and takes off to 49 m above the car park, then flies east at 4 m/s under
offboard velocity setpoints; a downward camera (640 x 512, 90 degrees) renders 30 frames per simulated second; every
2 simulated s the D3 RGB model (`runs/d3_lora_rgb/step-106`; Isaac has no thermal camera) answers a sentence written
by `m3ot.question` from the cars' boxes, through `skyground_vla.serve` on localhost (Isaac pins its own torch), while
the simulator waits. Boxes come from each car's 3D box projected with the frame's camera parameters (within a few
pixels of the instance masks; masks cost 0.5 s per frame in this scene).
result: the flight works end to end: 30 simulated s, 901 frames, 14 questions, video recorded. Speed, simulated s
per wall s: empty world, flying, no rendering 1.09; with the city 0.82 without rendering (0.75 before its physics
was stripped) and 0.33 rendering 30 fps (0.28 with the model's answers, 0.76 s each). Right lock 5 / 14 (36%,
exploratory; AirSim 83%).
decision: the real-time requirement fails in the city after three changes (render less often, strip collisions,
strip all physics); per the stop rule the owner decides: accept below real time for Isaac (PX4 is in lockstep, so
only wall time stretches), or keep real time as a D4b gate with a lighter scene.
notes: the realistic scene has vehicle-like props (white dumpster enclosures, bike racks) that the model picks, and
the vehicle models look unlike M3OT's or AirSim's from above; Isaac can generate exactly labelled training frames of
this kind for D5. PX4 accepts offboard only after a steady setpoint stream: the script streams for 2 simulated s and
waits for the heartbeat to report offboard. An orphaned PX4 from a crashed run held the MAVLink ports once; the run
script kills leftovers first.

## 2026-11-13 10:06  D4 closed: Isaac Sim may run below real time (#101)
config: the owner chose option 1 of #101 for D4b's real-time requirement.
decision: Isaac Sim may run below real time: PX4 runs in lockstep, so only wall time stretches. AirSim stays the
real-time simulator and the one comparable with DroneCATS; Isaac Sim + PX4 is for realism and product demos. D4b's
pass: the PX4 flight runs headless, frames reach the model in the loop, the flight is recorded, and its speed is
reported (0.33x with a 30 fps camera in the city scene, 1.09x in the empty world). D4 passes; tag `d4-simulators`.
notes: both simulators can open a window on a machine with a screen (`scripts/airsim.sh <world> window`,
`scripts/d4b_flight.py --window`); docs/workstation.md has the steps for the owner's workstation (RTX A4000, 16 GB),
where Isaac Sim and the model do not fit together, so the VM answers through an SSH-forwarded `skyground_vla.serve`.
Next: D5.

## 2026-11-13 10:08  Correction: AirSimNH's cars are parked (#100)
config: checking AirSimNH for D5's track tasks: the poses of its 78 cars (`simGetObjectPose`) did not change over
10 s.
result: every car is parked. The 2026-11-11 20:55 entry, #100 and the guide said the cars drive and gave that as the
reason the two D4a flights got different sentences; the reason is that each frame is captured at a slightly
different moment and drone position, so the car boxes and the generator's choices differ.
decision: corrected in the D4a entry, data.md, #100 and the guide. D5's moving targets will be cars moved by the
scenario script along the streets.

## 2026-11-13 11:35  D5 scenario suite in AirSimNH (#109)
config: DroneCATS's tasks are unreleased, so D5 uses the plan's fallback on our own episodes in AirSimNH (real
time). Inventory (`scripts/d5_inventory.py`): the drone placed 30 m above each car, only that car carrying a
segmentation ID; its colour from the RGB pixels under it (`scenarios/colours.py`: the median hue of strongly coloured
pixels when a quarter of them are, so a red car with a white roof is red; else black / grey / white by brightness).
Clear-cut colours only for targets (red 15, dark blue 12, white 12; 23 in-between, mostly silver with a blue tint;
8 hidden under trees). Moving and unique targets: the world's own car model (`Car_01`) spawned and painted yellow,
green or orange (no parked car has those colours), moved by script along the 7 streets.
result: 100 episodes frozen (`skyground_vla/scenarios/airsim_nh_{val,test}.jsonl`): val 20 (5 per task) west of
y = -64 m, test 80 (20 per task, 10 day + 10 simulated low light) east of it. Instructions: "Fly to the red car and
stop right above it." / "Follow the orange car ..."; parked targets get an extreme ("the topmost white car") when
another car in view could carry the same colour word. Chosen from candidates in seed order by a check in the
simulator (drone holds its start; target seen from the start for approach and track, not seen for search; a driving
target moves as planned): 2 candidates rejected (target hidden from the start view).
decision: success = within 5 m of the target's centre, "finished" declared, under 120 simulated s, no collision.
AirSimNH ignores AirSim's time of day (brightness unchanged in a test), so night is simulated low light: the RGB
frame darkened (gamma 1.5, x 0.22) with sensor noise, labelled as such; the synthetic thermal view is unaffected.
notes: AirSim ignores a teleport of a landed drone; the setup takes off first, teleports, and checks the position a
second later (retrying). Spawned objects survive a reset and are removed at each setup. With the drone facing north,
image up is north and image right is east (10.8 px per metre at 30 m).

## 2026-11-14 13:40  D5 grounding probe: the base model zero-shot (#110)
config: 200 frames from AirSimNH's val area (`scripts/d5_probe.py`, seed 0), 20-60 m up, 100 day / 100 simulated low
light, 63 painted / 137 parked targets, median 4 cars in view, sentences written as in the suite. Each frame is
taken by a bare camera (`scripts/airsim.sh AirSimNH cv`, ComputerVision mode) and each car's box from its own
segmentation mask; a car showing less than 60% of a whole car's pixels is never the target. Three models
(`runs/d5_probe.sh`), scored as single-shot locks (#77).
result: right lock, all / day / low / painted / parked: base zero-shot RGB (json) 85.0 / 90.0 / 80.0 / 98.4 / 78.8;
D3 LoRA RGB + synthetic thermal 83.5 / 87.0 / 80.0 / 98.4 / 76.6; D1 LoRA RGB 2x 82.0 / 89.0 / 75.0 / 90.5 / 78.1.
McNemar base vs D3 9 / 6 (p 0.61), vs D1 11 / 5 (p 0.21). Base model at 95% right: threshold 0.8462 (mean
confidence), answering alone 11.0%; AURC 8.78; right at 50% / 80% coverage 91.0 / 87.5.
decision: by #110's rule, the base model zero-shot (RGB, json answers) is D5's grounding model, with the operator
threshold 0.8462; no LoRA on simulator frames (85.0% is above 70%).
notes: none of the differences is significant; the rule's tie-break never came into play. 26 of the base model's 30
misses are extreme-position sentences, 18 in low light (blue 18, white 7, red 4): dark blue in shadow, silver taken
for white. Synthetic thermal cannot help colour words. Two generations of the probe were discarded before any
decision for wrong boxes: a teleported hovering drone flies back to its old set point tilting up to 25 degrees, so
its frames and masks disagreed (the bare camera puts boxes within 1 px of the projected car), and the ID view draws
the bits of a car seen between leaves, whose box spans the whole car. The D5 operator's truth box in flight comes
from a separate capture while the drone moves; to check in the smoke flights.

## 2026-11-14 13:40  D6 action outputs: words first, then velocities (owner)
decision (owner): D6 trains both action outputs. First the discrete actions (comparable to DroneCATS, the pass
criterion), then velocities (forward, right, down speeds and yaw rate as numbers on a fixed grid, 10 Hz, the
commands a real autopilot takes). The expert data records both at every step from the start, so the velocity
variant costs one training run; both compared on the same episodes (success, smoothness). Context: published drone
VLAs output words (DroneCATS), velocities (RaceVLA, CognitiveDrone, AutoFly, Exp2VLA) or future poses / waypoints
(UAV-Flow's Pi-0-UAV; NVIDIA's Alpamayo 2 Edge for cars, a 6.4 s trajectory from a diffusion action expert);
waypoint chunks stay in the plan after single steps work.

## 2026-11-14 14:18  D5 grounding probe without the target: D3 replaces the base model (#110)
config: a val smoke flight (`val-track-00`) finished on a red car after the orange target drove under a tree: the
base model, asked with the target hidden, answered the red car at 0.858, above its threshold. The probe had only
frames with the target, while in flight most questions come with it out of view. Added before running: 100 val-area
frames whose sentence names a paint colour no car in view carries (`scripts/d5_probe.py --empty`, split
`val_empty`), right = "none". Second rule, set before D1 and D3 were run on them: over all 300 frames, the model with
the most right answers replaces the base model only if McNemar against it gives p < 0.05; the threshold is chosen
for the model kept over the 300 frames.
result: "none" without the target: D3 76.0, D1 64.0, base 1.0 (the base model names some car 99 times in 100).
Right over all 300: D3 81.0, D1 76.0, base 57.0; D3 vs base 81 / 9, p 1.3e-15. D3's threshold (mean confidence,
95% right): 0.6823, answering alone 41.0% (base model: 0.8478, 7.33%).
decision: D3 (M3OT LoRA, RGB + synthetic thermal, plain answers) is D5's grounding model, threshold 0.6823.
notes: the first decision, on target frames only, missed the case that dominates a search; D3's own threshold had
counted no-target queries and so should this one have from the start. Both LoRAs learned "none" from their training
data (M3OT no-target queries, RefDrone's no-target expressions); the base model never did. The frames' ids were
written wrong by a shadowed variable (`name`) and rewritten from the frame numbers before scoring.

## 2026-11-14 15:09  D5 modular agent: first flights, fixes, first val round (#111, #112, #113)
config: `scripts/d5_fly.py` in AirSimNH (real time, the simulator paused while the model and the simulated operator
answer). Smoke flights on single val episodes first, each failure traced (`--trace`: pose, tilt and tracked box at
every control step, replayed by `scripts/d5_movie.py` as a 30 fps video), then the 20 val episodes flown once with
D5's grounding model (#110: D3 LoRA, RGB + synthetic thermal, plain answers, threshold 0.6823).
result: smoke, base model, before the fixes: 0 of 2 (one ran 460 m after its target, one 114 m); untuned direct
baseline 0 of 1 (gave up after 12 s, 59 m away). Val round (`data/runs/d5_val/modular_r4`): 65.0% (13/20); approach
60, search 80, track 60, search + track 60; day 66.7, low light 62.5; no collisions; median 50 s; 23.3 model calls
and 4.9 operator questions per flight; 0.29 s per model answer.
decision: keep the fixes below; descend up to 3 m/s within 20% of the centre (one flight timed out 3.9 m above its
target, still descending); regenerate the suite (#119) before the last val round and test.
notes: what the flights taught, one fix each. (1) The camera is fixed to the body: pitching 25 degrees to accelerate
shifts the picture about 150 px, the controller aimed at the shift, accelerated more, and ran away; the tilt is now
undone through the attitude before aiming (`control/follow.py`), commands ramp at 1.5 m/s^2, and following starts
from the current velocity rather than braking to a hover (braking threw the picture off the tracker within two
steps). AirSim's gimbal setting was tried and dropped: frames came out up to 120 px off at random. (2) CSRT clings
to the frame's edge: a box cut by the edge with its centre near it counts as lost, and a target found there is
flown to and looked at again; a close car filling the frame is kept. (3) CSRT keeps its first box size: the model
re-seeds it at 20 m and 10 m (the drone had finished over the car's end, 5.2 m from its centre), and the finish is at
3.5 m. (4) After a loss the drone goes back over the last seen point and searches around it, rather than resuming
the first spiral. (5) The simulated operator now judges the same paused moment the model saw: captured after the
resume, a drone searching at 5 m/s had moved a metre, enough to move a parked car's narrow box off a right answer.
(6) The control loop now keeps 10 Hz (it waited a full period after its own work, about 5 Hz). Val's failures:
the green car in low light never seen (the model answers "none"); `approach-02`'s "topmost red car" is ambiguous
(another red car peeks in at the top edge; none of the test episodes has this); two targets end under a tree's
canopy (#119); two moving targets never found by the spiral.

## 2026-11-14 17:31  D5 suite regenerated: targets clearly visible from the start and from above (#119)
config: val flights showed spawned targets ending at a tree's edge: seen from the side (the old check counted any
pixel as seen) but covered by the canopy from straight above, so the drone could find them and never finish over
them. `scripts/d5_episodes.py` now keeps a candidate only when the target shows at least 60% of a whole car's pixels
from the start (approach, track) or none at all (search), and at least 60% from 30 m straight over its final
position (a driving target's stop), as the inventory requires of parked cars. Candidates in the same seed order,
six times the number needed (the larger pool changes the candidates after the approach task). The setup now flies
to the start when a teleport does not hold (retrying with another take-off had climbed 6 m above the start).
result: 20 val and 80 test episodes kept (3 val episodes unchanged); 26 candidates rejected: 11 partly hidden at the
start, 10 hidden from above, 5 whose overhead check flight did not settle within 2 m. Contact sheet
`data/sim/d5_starts_119.png`.
decision: these are D5's episodes; the val rounds before them used the old set. Test has not been flown.
notes: the rejection by an unsettled check flight is conservative (it may drop a few valid far targets); it is the
same rule for every agent.

## 2026-11-14 23:53  D6 training: RL as a fixed third step (owner)
decision (owner): D6 keeps its order (SFT on expert demonstrations, then DAgger) and adds RL with a success reward
as a fixed third step rather than only on a plateau; val success is measured after each step, so each step's gain is
reported (an ablation), and the final test reads the best. Context: recent VLA work reports the largest gains from
RL with a binary success reward in simulation (SimpleVLA-RL, GRPO: 17.3 to 91.7 on LIBERO-Long from one
demonstration per task; RIPT-VLA: 4 to 97), provided supervised training already gives some successes; privileged
simulation experts as data sources are common (survey arXiv 2510.24795). Teachers: the privileged expert and, as a
variant, the D5 modular agent; grounding data mixed in against forgetting. DroneCATS's benchmark code is still
unreleased (its 2B model is public).

## 2026-11-15 00:18  D5 test, read once; D5 passes (#113, #114)
config: `queue_d5_test.sh`: the 80 regenerated test episodes (#119), each flown twice by the final modular agent
(`feat/d5-agent` at f703cca, plus the setup fix below) and then twice by the untuned direct baseline (#113: base
Qwen3.5-4B, RGB, one action per simulated second as JSON), nothing changed in between. Scored by
`scripts/d5_score.py`.
result: modular agent 82.5% [75.9, 87.6] (132/160): approach 92.5, search 95.0, track 90.0, search + track 52.5;
day 86.2, low light 78.8; no collisions; median 41.8 s to success; 17.6 model calls, 3.3 operator questions per
flight; 0.27 s per model answer. Baseline 0.0% [0.0, 2.3] (0/160), median about 10 s per flight (it declares
finished early); 0.85 s per answer. Paired 132 / 0, McNemar p 3.7e-40, gap 82.5 points.
decision: D5 passes by #114's rule (at least 25 points above the baseline, p < 0.05). The modular agent with D3 and
threshold 0.6823 is D5's system.
notes: 28 misses: 19 out of time (18 of them search + track: a driving target the spiral did not reach), 9 finished
away from the target (a wrong car or a tracker that slid off). 64 of 80 episodes were won in both flights, 4 in one.
Test is easier than val (70.0 on the last val round): val's 20 episodes hold more low-light and late-find cases, and
are too few to estimate well (interval 48-86). The run stopped once, before its 130th agent flight, in the episode
setup (a retry flew into a tree; #114 comment); the setup was fixed (climb first, reset last) and the run resumed
from the 129 recorded flights. Not comparable with DroneCATS's numbers: our episodes, and operator help.

## 2026-11-19 17:46  D6 expert, action space and training area (#124)
decision (owner): the first teacher is the privileged expert; the D5 modular agent as a teacher stays the variant.
The student never sees the target's position; only the student is scored (Learning by Cheating, R2R's shortest-path
expert do the same).
decision: words are velocities held for one step of 1 s, not distances. Probe first: AirSim's moveToPosition returned
from a 5-10 m step at 4-8 m/s and 6-14 degrees of tilt (it does not stop at its goal), and stopping after every step
averages about 1.3 m/s, too slow to search or to follow a car at 3-5 m/s. Horizontal speed is an eighth of the height
per second (5 m/s at 40 m, at least 0.5), vertical a quarter (1-3 m/s), ramped at 2.5 m/s^2 for the horizontal and
the vertical part separately; floor 2.5 m, ceiling 60 m. One decision per second, as the D5 baseline. A tenth word,
"stop" (brake, hold the height), because a drone following a car that still drives must slow down without descending:
lower, the words are slower than the car. The velocity labels (forward, right, down at 0.5 m/s, yaw rate at 10
degrees/s) are recorded at the same steps; 10 Hz set points come later as chunks of one decision.
decision: the expert acts on what the frame could show: the target's true position while at least 30% of a whole car
is in the frame or was within the last 5 s; otherwise D5's spiral (a waypoint within 8 m counts as reached), and after
a loss a new spiral around the last seen point. It decides from where the drone would stop if it braked now: the
command ramps down and the drone follows it about 0.7 s late (first-order lag: the command's braking distance plus
0.7 s at the drone's speed). A driving car is followed at the drone's height with the word whose velocity is closest
to the car's velocity plus 0.5/s times the offset; descent only once it stands.
decision: training episodes are a `train` split of the suite generated from the west part of the map (val's area),
from their own random stream, without val's parked targets (Car_139, Car_30); 36 of 6,000 candidates whose start
strayed up to 7 m onto the test side are dropped. Val stays D5's 20 episodes, test D5's 80. Disclosed with every
result: val's area is seen in training (val overestimates test); searches fly over the line, so the test area is not
wholly unseen. The west has no clear-cut white car (test has 4 white-car episodes).
decision: the recorder runs the simulator at 3x clock (`AIRSIM_CLOCK=3`): the same flight ended the same way (26 vs
28 steps, finished) in 20 s of wall time instead of about 40. The target's pixels are looked up only when it could be
in the frame (0.28 s each).
result: smoke flights, each failure traced. (1) Assuming instant braking, the expert overshot by 6 m and swung from
side to side until the time ran out (2 of 5 kept). (2) With a 0.7 s lag but the drone's speed in place of the
command, which runs ahead of it, still 3 m short; fixed (a track flight: straight over the car, finished in 16 s).
(3) Descending over a driving car lost it; (4) the car's velocity was taken one second back, so at the start it
looked parked; (5) in search mode it swung around a waypoint it could not stop on. After (1)-(2): 12 of 16 kept.
The remaining failures are cars that stop under a tree (0 px straight above them, the case D5's suite rejects) and
moving targets the spiral never reaches; a check from above by a paused teleport did not render the moved car, so
impossible candidates are flown and dropped (about 75 s of wall time each).
notes: storage about 0.12 MB per step (RGB JPEG 0.11, thermal PNG 0.014), about 6 MB per kept episode.

## 2026-11-19 19:04  D6 pilot stage 1, end-to-end check, the expert's val ceiling (#125, #126, #127)
config: stage 1 of #125 (`scripts/d6_record.py --per-task 10`, 3x clock, from main at 8860ce9); then the end-to-end
check of #125's rule 3 from `feat/d6-sft`: the data reader (`data/d6expert.py`), a training smoke (`scripts/smoke.sh
d6_sft --dataset d6expert --answer action --sensors rgb tir --eval-splits dev`), the smoke model flown on two val
episodes (`scripts/d6_fly.py`); then the expert itself on D5's 20 val episodes (`--suite val`), its ceiling on what the
policy is judged on (no data kept).
result: stage 1 kept 40 of 55 candidates (approach 10 / 10, search 10 / 16, track 10 / 15, search + track 10 / 14),
2,153 steps, 43 min of wall time, 275 MB. Words: down 597, forward 484, back 435, left 307, right 284, finished 40,
stop 6. In search episodes the target is first seen after a median 55 s (8-95 s) and the expert needs about 27 s
more to finish; the failures are cars that stop where they cannot be seen from above, the spiral not reaching the
target, and four searches out of time 3.4-4.7 m from the car, still descending. End-to-end check: every step loads
(dev holds 1 episode, 26 steps: the id hash puts few of 40 episodes there; eval now takes the whole split when it is
smaller than the limit, it had stopped the first smoke); training smoke loss 0.656 at step 10 to 0.095 at step 30,
parse 100.0%, dev accuracy 50.0% (26 steps, after 64 samples: no signal), 4.1 s per step at batch 16, 21.6 GB peak;
the smoke model flew both val episodes without an error (120 decisions each, 0 invalid; "forward" 120 times, 593 m
away, and "stop" 106 times: no skill, as expected), 0.264 s per decision (RGB + thermal, unmerged adapter). Expert on
val: 18 / 20 (approach 5 / 5, search 4 / 5, track 5 / 5, search + track 4 / 5); its searches finished at 85, 94, 106
and 117 s of the 120 s.
decision: rule 3 passes. The expert is a good teacher (90% on val; the D5 agent's last val round: 70%), but its
searches end too close to the time limit for a student that will be a little slower: a faster expert is probed on
the same 20 episodes before stage 2 (8 m/s at 40 m, a fifth of the height per second; 4 m/s vertical); kept if it
keeps at least 18 / 20 and its searches end clearly earlier, and then stage 1 is recorded again with it so all
demonstrations come from one expert.
notes: four videos of stage-1 episodes (one per task, 2x speed, motion-interpolated to 30 fps) in data/guide/d6/.

## 2026-11-19 19:16  D6 words faster: 8 m/s at 40 m, 4 m/s vertical (#124, #125)
config: the same expert with a fifth of the height per second horizontally (8 m/s at 40 m, at least 0.5) and up to
4 m/s vertically, on D5's 20 val episodes at 3x clock (`data/runs/d6_expert_val_fast`), against the 5 m/s / 3 m/s
expert (`data/runs/d6_expert_val`).
result: 20 / 20 (5 m/s: 18 / 20). Searches end at 34-98 s (85-117 s, one out of time); search + track 5 / 5 (4 / 5);
approach 13-19 s (16-34 s); track about the same (22-56 s).
decision: the faster words are D6's action space. The 40 stage-1 episodes of the slower expert are set aside
(`data/d6/expert/pilot_slow`), so every demonstration comes from one expert; stage 2 records into
`data/d6/expert/pilot` from scratch. The end-to-end check (#125 rule 3) holds: the data format and the pipeline did
not change. Rule 1 is applied to the first stage-2 failures as they come.

## 2026-11-19 19:19  D6 SFT on the expert pilot: config and decision rules (#127)
config: `runs/d6_sft.sh` after stage 2 of #125 (about 1,000 kept episodes of the faster expert, about 40,000
steps): Qwen3.5-4B + LoRA, thermoground's recipe (r 16, alpha 32, dropout 0.05, the LLM's 248 linear projections,
lr 1e-4 cosine, 3% warmup, batch 16, 2 epochs, bf16, loss on the answer only); RGB (simulated low light where the
episode is low light) + synthetic thermal, the action question (instruction, height, position from the start, speed,
last five words), one word as the answer. Smoke first on the new data. Teacher-forced dev accuracy (per word) and
parse rate every 400 steps. Then the last checkpoint flown on D5's 20 val episodes twice each at real-time clock,
against the untuned base model with the same action execution on the same 40 flights.
decision rules (set before the run): (1) stop at step 800 if dev accuracy is not above always naming the most common
word in dev; (2) the SFT result is the last checkpoint, flown on val and compared with the base model (paired
McNemar); (3) DAgger (#128) follows whatever val gives: SFT's number is its own step in the D6 table.
notes: the whole chain (stage 2, smoke, the run with rule 1 at step 800, both val rounds, scoring) runs from main at
ea04370 as one detached queue.

## 2026-11-19 21:49  D6 DAgger round 1: config and decision rules (#128)
config: after SFT's val flights (#127), its last checkpoint flies new training episodes (`scripts/d6_record.py
--adapter runs/d6_sft/last --seed 1 --per-task 50 --out data/d6/dagger/r1`: 200 episodes of the train split from a
seed the demonstrations did not use, tasks interleaved, 3x clock, the model answering with the simulator paused)
while the expert labels every state it visits; every episode is kept, flown well or not, and the model's own words
are its history, as in flight. Training continues from the SFT adapter (`--init-adapter runs/d6_sft/last`) for one
epoch over the demonstrations plus round 1 (dataset `d6dagger`; dev stays the demonstrations' dev), the recipe
otherwise unchanged. Then the val flights as for SFT (D5's 20 val episodes twice, real-time clock), paired with SFT's
40 flights.
decision rules (set before the run): (1) round 1's val number is D6's "+ DAgger" step, whatever it is; (2) a second
round (seed 2, 200 episodes flown by the round-1 model, training from its adapter over all the data) runs only if
round 1 raised val success by at least 5 points over SFT; at most three rounds; (3) otherwise RL (#129) starts from
the better of SFT and the last DAgger round by val success, a tie going to the later round.
notes: every DAgger episode logs the share of steps where the model named the expert's word ("agrees"): accuracy on
the model's own states, the number DAgger is meant to raise. Expected cost: about 5 h of flying, 4.5 h of training,
1.5 h of val flights.

## 2026-11-20 07:50  D6 pilot stage 2: 1,000 expert episodes (#125)
config: stage 2 of #125 with the faster words (`scripts/d6_record.py --per-task 250 --out data/d6/expert/pilot`, 3x
clock, from main at ea04370), 2026-11-19 19:18 to 2026-11-20 07:48 UTC (12.5 h).
result: 1,000 of 1,207 candidates kept (82.9%), 44,077 steps, 5.9 GB: approach 250 / 267 (day 136 / 136, low light
114 / 131), search 250 / 283, track 250 / 313, search + track 250 / 344; mean steps per kept episode 18.2 / 55.0 /
40.9 / 62.2. Words: down 28.4%, back 20.5%, forward 18.6%, left 15.4%, right 10.6%, stop 4.1%, finished 2.3%, up
0.1%; the expert never yaws. Every failure is a time-out (0 collisions, 0 finished too far away); 74 targets never
seen, 133 seen but not reached in 120 s. Failure rate by where the car starts: east end of y = -126 39%, under the
trees at x = 77-83 47%, the tree-lined x = -125 / -131 roads 23%, the rest of y = -126 14%, elsewhere 9%. Approach
fails only in low light because low-light approach targets are spawned cars on the streets and day ones are parked
cars; 16 of its 17 failures were never seen. In 20 of the first 72 failures (looked at one by one) the expert sees the
car from height, loses it while descending, climbs and repeats until time runs out; 18 of them at the hidden spots
above. The kept episodes hold 40 climbs after a descent in 11 of 1,000.
decision: rules 1, 2 and 4 hold (no expert bug; every task keeps more than half; 32 GB free), so the data is accepted
and SFT (#127) starts on it.

## 2026-11-20 08:43  D6 dev evaluations every 800 steps for DAgger (#128)
SFT's first dev evaluation (#127, step 400) took 737 s for the 5,230 dev steps, so evaluating every 400 steps costs
about 2.5 h of a 7.8 h run. Dev accuracy decides nothing in #128 (its rules read val flights), so DAgger round 1
evaluates every 800 steps instead (about 4 evaluations), on the whole dev split as SFT does.

## 2026-11-20 12:49  D6 SFT resumed after the VM stopped; early stop on dev accuracy (#127)
The VM was hibernated at about 08:48 UTC (no balance), at step ~730; the run continued from its step-600 checkpoint
at 12:35 UTC from main at c3e49b8 (#138 and #140 add DAgger and docs only). Step 400: dev accuracy 82.3% vs 28.5% for
always "down"; one evaluation of the 5,230 dev steps takes 737 s, so later evaluations run every 800 steps.
decision (owner): an early stop, set before any result after step 400. The run goes on in 800-step segments with a
dev evaluation at the end of each; from step 1600 on it stops when dev accuracy is not at least 1 point above the best
earlier evaluation. The SFT model is the checkpoint with the best dev accuracy (the earlier on a tie), replacing rule
2's last checkpoint; it is flown on val and DAgger (#128) starts from it.

## 2026-11-20 18:22  D6 SFT result: 67.5% val success (#127, #126)
config: SFT (#127) stopped by the owner at step ~3490 of 4,856 (dev gains had shrunk to about a point per 800 steps);
the SFT model is the step-3200 checkpoint, the best evaluated. Flown on D5's 20 val episodes twice at real-time
clock (`scripts/d6_fly.py --split val --flights 2`), then the untuned base model on the same 40 flights with the same
action execution; scored with `scripts/d5_score.py` (`data/runs/d6_val/score.txt`).
result: dev accuracy by step 82.33 / 85.54 / 88.83 / 89.87 / 90.98 (400 / 800 / 1600 / 2400 / 3200). Val success
SFT 27 / 40 = 67.5% [52.0, 79.9] (approach 6 / 10, search 8 / 10, track 5 / 10, search + track 8 / 10; day 15 / 24,
low light 12 / 16), base 0 / 40; paired 27 / 0, exact McNemar p 1.5e-8. SFT: 0 collisions, 0 invalid answers in
2,383 calls, median 30.2 s to success, 0.255 s per answer. Base: 301 invalid answers in 1,328 calls; it mostly says
"right" and "finished" within seconds. SFT failures: 4 flights repeat one word for the whole 120 s (val-approach-01
"back" / "forward" x103, val-search-04 "forward" x114 twice) and fly hundreds of metres away, a fifth nearly so
(val-search_track-00); 4 track flights loop on "stop" / "forward" / "back" 8.6-71.5 m from the car; 4 declare
finished too far away (6.2, 7.8, 24.2, 49.6 m).
decision: SFT's val number is 67.5%, D6's first step. DAgger round 1 (#128) starts from the step-3200 checkpoint
as pre-registered. The repeated-word flights look like the copycat failure of conditioning on the model's own last
five words (not yet checked against the frames); DAgger labels exactly those states. For reference only, DroneCATS
reports 31.2% for NAVER's fine-tuned 2B and 64.4% for its best model on its own, unreleased benchmark; ours are D5's
val episodes with the same success rule, so the numbers are not the same test.

## 2026-11-21 02:36  D6 DAgger round 1: 95.0% val success; round 2 runs (#128)
config: as pre-registered (2026-11-19 21:49). The SFT model flew 200 train episodes (seed 1, 50 per task, half low
light) while the expert labelled every visited state (`data/d6/dagger/r1`, 11,109 steps, 1.8 GB, 2 h 43 min); one
epoch from the SFT adapter over the demonstrations plus round 1 (49,956 samples, 3,122 steps at 4.0 s, 3 h 26 min
plus four dev evaluations of 12.6 min); val flights of the last checkpoint paired with SFT's.
result: recording, the SFT model on train episodes: success 140 / 200 (approach 47, search 39, track 22, search +
track 32 of 50), the expert agrees with its word on 59% of its steps (track 40%); 39 time-outs, 32 flights end more
than 100 m away. Smoke 0.160 / 0.010 / 0.0006, parse 100%. Dev accuracy 88.51 / 90.80 / 92.20 / 92.56 at steps 800 /
1600 / 2400 / 3122, against 90.98 for the SFT model (paired on the 5,230 dev steps 196 / 113, p 2.7e-6). Val success
**38 / 40 = 95.0%** [83.5, 98.6] (approach 10 / 10, search 8 / 10, track 10 / 10, search + track 10 / 10; day 22 / 24,
low light 16 / 16) vs SFT 27 / 40; paired 12 / 1, exact McNemar p 0.0034. 0 collisions, 0 invalid answers, 0.255 s
per answer. Four of SFT's five fly-aways, all its track loops and its four far "finished" calls are fixed; the
failures are val-search-00 flight 0 (searched to the limit, 7.6 m away, never declared finished; SFT solved it) and
val-search-04 flight 1 (drifted 129 m; SFT flew 888 m away on it). Slower where both succeed: median 34.3 s vs
29.7 s over those 26 flights.
decision: rule (1): D6's "+ DAgger" step is 95.0% val. Rule (2): +27.5 points (needs 5), so round 2 runs: the
round-1 model flies 200 train episodes (seed 2), one epoch from its adapter over the demonstrations plus rounds 1 and
2 (dataset `d6dagger2`, #143), the same val flights paired with round 1's. Val can show at most +5.0 points from
here (40 / 40), so round 3 runs only on a perfect round 2; otherwise RL (#129) starts from the better of rounds 1 and
2 by val success, a tie going to round 2.
notes: the gain is on SFT's failure modes (fly-aways, loops), the states DAgger labels. To keep 20 GB free for round
2, the unevaluated checkpoints of the SFT and round-1 runs (every 200 steps) and both smoke runs were deleted; the
evaluated ones (SFT 800 / 1600 / 2400 / 3200 and 3400 where it stopped, round 1 800 / 1600 / 2400 / 3122) and the
dev predictions stay. SFT's step-400 checkpoint went too, its dev predictions are kept.

## 2026-11-21 12:27  D6 DAgger round 2 resumed after the VM stopped (#128)
The round-2 recording (200 train episodes flown by the round-1 model, seed 2) finished at 05:25 UTC: success 166 /
200 (approach 46, search 42, track 40, search + track 38 of 50; low light 79 / 99), against 140 / 200 for the SFT
model in round 1. Smoke 0.0847 / 0.0015 / 0.0001, parse 100%. The VM stopped at about 06:55 UTC (no balance) near
step 1,090 of 3,850, after the step-800 dev evaluation (89.58%, round 1 at step 800: 88.51%). The run continued
from its step-1000 checkpoint at 12:13 UTC from main at 11ad58e (`data/tmp/queue_d6_dagger2b.sh`: the rest of the
epoch, then val flights paired with round 1's).

## 2026-11-21 12:27  D6 RL: config and decision rules (#129)
config: GRPO with a binary success reward (`scripts/d6_rl.py`, `runs/d6_rl.sh`), started from the better DAgger
round by val success (#128 rule 3, a tie going to the later round). Each iteration takes the next 8 training
episodes from seed 3 (no earlier step used it; tasks interleaved, half low light) and flies each 8 times at 3x clock
with words sampled at temperature 1 (no top-k or top-p); a flight's reward is 1 when it succeeds by the suite's rule
(#109), else 0. Advantages are normalised within each episode's 8 flights; groups that all succeed or all fail are
dropped; every step of the remaining flights (answers that are not a word excepted) enters one pass of 4 optimiser
steps of the PPO-clipped surrogate (clip 0.2 below, 0.28 above as DAPO, token-level mean, no KL term), AdamW at a
constant lr 2e-5 (a fifth of SFT's peak), clip 1.0, LoRA dropout off so the flights and the update see one policy.
12 iterations: 96 episodes, 768 flights. The adapter is saved after every iteration.
decision rules (set before the run): (1) smoke on four seed-2 episodes the round-1 model failed
(`--seed 2 --ids train-track-00 train-search-01 train-track-03 train-search_track-03 --iterations 1 --episodes 4
--group 4`): passes when parse is above 90%, at least one group is mixed, the update raises the advantage-weighted
log-likelihood on its own steps and `--resume` reloads the state; (2) iteration 1 has fewer than 2 mixed groups of 8:
stop and restart at temperature 1.5 (more diverse flights), once; (3) collapse: two consecutive iterations each 10
points or more below iteration 1's flight success stop the run, and the RL model is the last iteration before them;
otherwise it is iteration 12; (4) the RL model flies D5's val episodes twice at real-time clock, paired with the
round it started from; that number is D6's "+ RL" step, whatever it is; (5) D6's final model for test (#131) is the
best of SFT, the last DAgger round and RL by val success, a tie going to the later step.
notes: each iteration's flights are on new episodes, so their success is the sampled policy on unseen training
episodes (the RL curve); val flights are greedy. Expected cost: about 52 s per flight (the round-2 recording), so
55 min of flights and about 10 min of update per iteration, 13 h in all, plus 1.5 h of val flights. Val has little
room left (round 1: 38 / 40), so the RL gain may show more in the flight success curve and on test.

## 2026-11-21 17:14  D6 DAgger round 2: 92.5% val success; RL starts from round 1 (#128)
config: as pre-registered (2026-11-21 02:36). The round-1 model flew 200 train episodes (seed 2) while the expert
labelled every visited state (`data/d6/dagger/r2`, 11,655 steps, 1.9 GB); one epoch from the round-1 adapter over
the demonstrations plus rounds 1 and 2 (61,611 samples, 3,850 steps at 3.9 s, resumed from step 1,000 after the VM
stop); val flights of the last checkpoint paired with round 1's.
result: recording, the round-1 model on train episodes: success 166 / 200, the expert agrees with its word on 76% of
its steps (the SFT model in round 1: 140 / 200, 59%). Dev accuracy 89.58 / 91.22 / 92.07 / 93.12 / 93.14 at steps
800 / 1600 / 2400 / 3200 / 3850, against 92.56 for the round-1 model (paired on the 5,230 dev steps 109 / 79,
p 0.034). Val success **37 / 40 = 92.5%** [80.1, 97.4] (approach 9 / 10, search 9 / 10, track 10 / 10, search +
track 9 / 10; day 22 / 24, low light 15 / 16) vs round 1 38 / 40; paired 2 / 3, exact McNemar p 1. 0 collisions,
0 invalid answers, 0.257 s per answer; median 38.3 s vs 41.3 s over the 35 flights both solved. Round 2 solves
round 1's two failures (val-search-00 flight 0, val-search-04 flight 1) and fails three flights round 1 solved:
val-approach-00 flight 1 (declared finished 21 m away), val-search-02 flight 1 (forward / back for the whole
120 s, ended 68 m away) and val-search_track-05 flight 1 (low light, forward / back, ended 209 m away).
decision: rule (3): round 2 is not perfect, so no round 3; RL (#129) starts from round 1 (`runs/d6_dagger1/last`),
the better round by val success (38 vs 37). D6's "+ DAgger" step stays round 1's 95.0%; round 2's 92.5% is
reported next to it. #129 rule (5) names "the last DAgger round" as a candidate for the final model; read here,
before any RL result, as the round RL starts from (round 1), the DAgger step's number.
notes: round 2 matches the expert more often on its states (dev +0.6 points, significant) but flies no better on val:
the difference is one flight each way, within noise, and val has little room above 38 / 40. The two new long
failures are the forward / back dithering that round 1 had removed, now in single flights. Kept from round 2: the
evaluated checkpoints (800 / 1600 / 2400 / 3200 / 3850) and the dev predictions; the others and the smoke run were
deleted to keep 20 GB free for RL.

## 2026-11-21 18:20  D6 RL stopped by the owner; the final test runs on DAgger round 1 (#129, #131)
result: the RL smoke passed rule (1) (#129 comment: 1 / 16 flights on four episodes the round-1 model failed, one
mixed group, parse 99.95%, objective 0.103 -> 0.153 on its own steps, `--resume` reloads; update 0.86 s per trained
step, so the 12 iterations would have taken about 16 h, not 13). The full run started at 17:45 UTC and flew 56 of
iteration 1's 64 flights before it was stopped, no update made: 54 / 56 succeeded at temperature 1 on new training
episodes, only 2 of the 7 groups were mixed.
decision (owner): stop RL. The word model is the baseline; at 38 / 40 val there are at most two flights for RL to
win, too few to measure a gain, and 16 GPU-hours go to the parts of the phase that matter: the final test of the
baseline (#131), then the action head (#130). D6's "+ RL" step is reported as not run. #129 rule (5) without RL:
D6's final model is DAgger round 1 (`runs/d6_dagger1/last`, val 38 / 40; SFT 27 / 40, round 2 37 / 40).
Test (#131, set before any test flight is scored): `scripts/d6_fly.py --split test --final --flights 2` on D5's 80
test episodes at real-time clock (`data/tmp/queue_d6_test.sh`, started 18:18 UTC, `data/runs/d6_test/dagger1`),
read once; paired exact McNemar against the D5 modular agent and the untuned direct baseline on the same 160 flights
(`data/runs/d5_test/`); D6 passes when its test success is above NAVER's fine-tuned 2B (31.2%), reported next to it
and to the frontier models (55-64%) with the caveat that the episodes are ours. Speed is measured the stage's way
afterwards (seconds per decision at batch 1 with the merged adapter, peak memory).
notes: the RL code (`scripts/d6_rl.py`, `skyground_vla/rl.py`) stays on main for later, e.g. the action-head model.
The partial iteration's 56 rollouts stay in `data/runs/d6_rl`; the smoke run (`runs/smoke_d6_rl`, 496 MB) too.

## 2026-11-21 22:30  D6 test: 82.5% success, the word baseline passes (#131, #152)
config: as pre-registered in the 18:20 entry. `runs/d6_dagger1/last` flew D5's 80 test episodes twice at
real-time clock (`data/runs/d6_test/dagger1`, 18:18 to 22:14 UTC), read once and scored with `scripts/d5_score.py`
against `data/runs/d5_test/{modular,direct}`.
result: 82.5% [75.9, 87.6] (132 / 160). By task: approach 82.5, search 97.5, track 92.5, search + track 57.5. Day
76.2, low light 88.8. No collisions, no operator questions, 54.0 model calls per flight, median 44.3 s to success.
Paired against the D5 modular agent: 13 / 13, p 1 (D5 is also 82.5%, with 3.3 operator questions per flight).
Against the untuned direct baseline: 132 / 0, p 3.7e-40. Speed: decisions in the flights were already timed with the
adapter merged, at batch 1, RGB + thermal: median 0.26 s, p90 0.33 s over 8,634 decisions. Peak GPU memory is
8.7 GB, from one val flight (`data/runs/d6_speed/dagger1`, val-approach-01). `scripts/d6_fly.py` records it now
(#152).
decision: D6's word baseline passes. 82.5% is above NAVER's fine-tuned 2B (31.2%), reported next to the frontier
models (Gemini 3.7 Flash 64.4, Gemini Robotics-ER 2 57.5, GPT-5 55.0), with the caveat that the episodes are ours.
D6's word baseline is finished: SFT 67.5 -> DAgger 95.0 val, 82.5 test, RL not run. Next is the action head (#130):
research first, no GPU, then a design agreed with the owner.
notes: val (95%) overestimated test by 12.5 points. The drop sits in two places.
- Daylight approach, 7 of 20 flights. The target is a parked car among others. In 6 of the 7 flights the drone stopped
  within 1.1 m above a different parked car and said finished, twice above a car of another colour (blue or red for
  "the topmost white car"). The 7th climbed to 83 m and ran out of time.
  - The test's 10 parked targets are cars never used in training. Training had 136 parked-car episodes on other cars.
  - Val had only 3 parked-car episodes, all passed.
  - This is a grounding error. D5's grounding model failed only episode 04 here. It is a reason to try the D3
    grounding adapter as the VLA's starting point (the plan's variant) when the action-head model is trained.
- Search + track, 17 of 40 flights: time up 80 to 280 m away after the car left the view. 12 of them also failed
  for D5 (episodes 11, 12, 13, 20, 24, 26), so these are the suite's hardest episodes.
The day / low-light gap comes from those parked-car episodes, not from the light: only daylight approach uses parked
cars. The guide videos are replayed frame by frame in the simulator (#151); one replay timed out on spawning the
target in a reused world, so each video now gets a fresh world.

## 2026-11-21 23:51  D6 word baseline closed out: tag, model backups, cleanup, retrospective (#131)
decision (owner): tag the tested baseline before the action-head work, back up the trained models off the VM, then
remove intermediate checkpoints.
- Tag `d6-word-baseline` on f5b5c5e (the merge with the test result). D6's milestone stays open for the action head
  (#130), so this is not the stage tag.
- Backups: each stage's final model is attached to its tag's GitHub release (d1-refdrone also has the 2x run's last
  state for #58). All five tars were downloaded back and checked against their SHA-256. The table is in
  docs/data.md. Before this, every trained model existed only on the VM's volume.
- Cleanup: 97 checkpoint folders removed (about 15.5 GB): the intermediate steps of every training run, the
  optimizer-state `last` of finished runs whose final step is kept, all smoke-run checkpoints (`runs/smoke_d6_rl`
  too, though the 18:20 entry kept it), and `d6_sft/last-step3400`. Predictions, metrics and logs are all kept.
  Volume free 22 -> 38 GB. The root disk has 25 GB free and holds no checkpoints.
retrospective:
- Worked: the scripted expert with privileged state gave clean labels at every step. DAgger was the step that
  mattered (val 67.5 -> 95.0, p 0.003). Flying the same episodes as D5 made every comparison paired.
- Missed: val had only 3 parked-car episodes, so the wrong-car failure (6 test flights) did not show until test.
  Before trusting a val split, count its episodes by kind (target type, distractors, light) against test's.
- Missed: time estimates. RL's 12 iterations were 16 h, not 13; the test took 3.9 h, as estimated, but the long
  tasks came last and I reported the halfway pace. Estimate from the slowest kind of episode, not the average.
- Kept to plan: RL was a fixed step, and the owner stopped it once val left no room to measure a gain. Test was read
  once, with the protocol written first.
- Carry into the action head: compare it with this tag on the same 160 test flights, read once, and add parked-car
  and lost-target episodes to val before deciding anything on val.

## 2026-11-22 00:08  D6 action head: research done, DroneCATS released (#130)
result: the reading list is finished (part 1 and part 2 on #130).
- Continuous output beats tokens. L1 regression after one parallel pass matches diffusion (OpenVLA-OFT on LIBERO:
  95.3 vs 95.4) at a fraction of the cost. Token schemes stay slow (FAST: about 750 ms per chunk).
- A freshly initialised head harms the backbone unless it is insulated (knowledge insulation: keep the discrete
  action loss on the backbone, stop the head's gradients, co-train on vision-language data).
- On Qwen3.5, appended meta-query tokens with small heads work (CosFly-VLA, UAV tracking on Qwen3.5-0.8B), so the
  causal Gated DeltaNet layers are not a blocker.
- The 2026 UAV trackers add target-box and visibility heads beside the action expert. Those two heads aim at both of
  our test failures (the wrong parked car, the car lost in search + track).
Candidates: A, query tokens + MLP regressing a velocity chunk; B, the same queries + a small flow-matching expert;
C, auxiliary box and visibility heads on A or B. Shared recipe: word loss kept with insulation, D3 grounding
co-training, heads warmed up with the backbone frozen, then DAgger. Leaning A + C first. The expert's velocity labels
are 1 Hz, so a 10 Hz chunk needs the expert data recorded again (no GPU).
notes: DroneCATS published its benchmark on 2026-11-20 (github.com/naver-ai/DroneCATS, Apache-2.0): AirSim 1.8.1, NH
plus campus and blocks, 80 single-drone episodes, continuous `go` offsets plus `rotate` and `finished`. Most
targets are not cars (SUV, cyclist, drone, furniture, small objects). The cyclist is a person, a target class the
owner has not planned. Whether this changes D6's order is the owner's call. Design and pass criterion follow with the
owner, question by question.

## 2026-11-22 00:29  D6 action-head design postponed by the owner (#130)
decision (owner): the design discussion waits until the owner has read the guide page and the research notes; it
starts in the next session, question by question (what it is built for: our suite or DroneCATS; which head; the
pass criterion). Nothing is queued. DroneCATS's code is cloned to `data/dronecats` (01fa42a) for reading only;
nothing from it has been run. Its as-is probe is not worth a day of wiring: its forward camera at 1.5 m, indoor
missions and non-car targets are all new to our top-down car model, so the expected score is near 0.
