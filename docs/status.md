# Status

- Stage: D2 (DVRef, RGB + thermal at night), finishing the baseline set. Done: zero-shot RGB and RGB + thermal (#38), LoRA RGB only and RGB + thermal (#40); the night gate passes on val. Running, detached: D1 dev evaluations (final model, zero-shot; #14), then D1 speed (#16), thermoground's S2 on DVRef (#39), then `runs/d2_final.sh` (gate decision file, test read once for both models, speed of both). Expected end ~08:00-10:30 UTC on 11-11.
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54). D2 val (F1_inst / Acc_inst / F1_img / Acc_img): zero-shot RGB 59.27 / 42.11 / 51.70 / 34.87; LoRA RGB 69.62 / 53.96 / 68.98 / 54.47 (night Acc_img 27.10); LoRA RGB + thermal 83.83 / 72.54 / 79.44 / 67.22 (night Acc_img 57.92, McNemar 23 / 239, p 2e-46).
- Open: the docs PR for this entry until merged. Queue scripts and logs: `data/tmp/queue_d2_lora.sh`, `queue_d1_dev.sh`, `queue_d1_speed.sh`, `queue_d2_end.sh` (each waits for the one before).
- Next: post the D2 test numbers (#40) and #39, close D1's #14 / #16; then one results page with every reference number and its predictions file, so later changes are compared on the same samples; guide pages (#18, #41).
- Blocking: nothing. Owner's decisions pending from the 2026-11-10 research scan (DVGBench eval, geolocation, release timing); parked until the baseline is done.
