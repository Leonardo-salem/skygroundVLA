# Status

- Stage: Phase 2 D1 (RefDrone), ending by the owner's limit (2026-10-24): #27 stops at step 600 (~15:50 UTC), is scored on full val, and test is read once for the better of #13 and #27@600 (`data/tmp/queue_d1_end.sh`, detached). D2 next.
- Best val numbers (F1_inst / Acc_inst / F1_img / Acc_img): #13 (1x, full val) 50.42 / 33.77 / 40.07 / 25.42; #27 at step 400, 400-expression subset: 50.92 / 34.19 / 33.75 / 20.50. Bar: NGDINO-B test 72.51 / 57.22 / 57.84 / 42.54.
- Open: no PR. GPU queue after the test read: #27 step 600 on dev at 2x, then zero-shot dev (#14).
- Next: D1 results, speed (#16) and guide page (#18); then D2 (aerial RGB-thermal grounding set from DroneVehicle labels).
- Blocking: nothing. Root disk 11 GB free (below the 20 GB guideline; all writes go to the data volume; `uv cache clean` would free ~18 GB, owner's call).
