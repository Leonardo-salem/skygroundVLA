# Status

- Stage: D1 (RefDrone) closed: test 71.72 / 56.17 / 59.71 / 44.09 vs NGDINO-B 72.51 / 57.22 / 57.84 / 42.54 (ahead on both image-level columns, within a point on the others); finishing the run is postponed (#58). D2 (DVRef, RGB + thermal at night): dataset built and hand-checked; no D2 run has started. Paused by the owner 2026-10-24 21:20; nothing running.
- Best numbers: D1 test above; D1 val (F1_inst / Acc_inst / F1_img / Acc_img) 52.36 / 35.53 / 38.52 / 24.23 (val is ~19 points harder than test).
- Open: no PR, no branch. To resume the GPU work, in order: `runs/d2_zs.sh` (#38); `scripts/smoke.sh d2_rgb --dataset dvref --eval-splits val --sensors rgb --batch-size 4 --grad-accum 4 --eval-batch-size 32`, check loss drops and parse > 90%, then `runs/d2_lora_rgb.sh`; the same with `d2_rgbt` / `--sensors rgb tir` / `runs/d2_lora_rgbt.sh` (#40); then `runs/d1_zs_dev.sh` (#14). `data/tmp/queue_d2_zs.sh` and `data/tmp/queue_d2_lora.sh` chain exactly these, detached (start both with nohup).
- Next: D2 judged by the rule in #40 (night, +1 point, McNemar p < 0.05); D1 speed (#16) and guide page (#18).
- Blocking: nothing. Root disk ~11 GB free (all writes go to the data volume). Run the session inside tmux so a dropped connection does not end it.
