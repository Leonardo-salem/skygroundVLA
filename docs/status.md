# Status

- Stage: D1 (RefDrone) closed: test 71.72 / 56.17 / 59.71 / 44.09 vs NGDINO-B 72.51 / 57.22 / 57.84 / 42.54 (ahead on both image-level columns, within a point on the others); finishing the run is postponed (#58). D2 (DVRef, RGB + thermal at night) in progress: dataset built and hand-checked, baselines and fine-tuning queued.
- Best numbers: D1 test above; D1 val (F1_inst / Acc_inst / F1_img / Acc_img) 52.36 / 35.53 / 38.52 / 24.23 (val is ~19 points harder than test).
- Open: no PR. GPU queue (detached, data/tmp/queue_*.sh): D1 dev at 2x, zero-shot dev (#14), D2 zero-shot RGB vs RGB + thermal (#38), D2 LoRA RGB then RGB + thermal (#40).
- Next: D1 speed (#16) and guide page (#18); D2 results judged by the rule in #40 (night, +1 point, McNemar p < 0.05).
- Blocking: nothing. Root disk ~11 GB free (all writes go to the data volume).
