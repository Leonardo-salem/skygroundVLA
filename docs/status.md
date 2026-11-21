# Status

- Stage: D6, the VLA. SFT (#127) val success 67.5% (27 / 40); DAgger round 1 (#128) 95.0% (38 / 40), round 2 92.5% (37 / 40, paired p 1). RL (#129) stopped by the owner after its smoke passed (no room to measure a gain at 38 / 40); the final model, DAgger round 1, flies the test (#131, `data/tmp/queue_d6_test.sh`, started 18:18 UTC 2026-11-21, about 4 h).
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54). D2 test night Acc_img 55.30 with thermal (RGB only 29.35). D3 tracked 5 s: val 61.80, test 96.23; 0.81 s to lock. D4 right lock: AirSim 80.0%, Isaac 36%. D5 test success 82.5% (search + track 52.5%, low light 78.8%). D6 val: SFT 67.5%, + DAgger 95.0% (round 2 92.5%), RL not run. All in [results.md](results.md) and the notebook.
- Open: nothing.
- Next: D6's test result and speed (#131, about 22:30 UTC 2026-11-21), results.md and the guide page; then the action-head research (#130, no GPU) and its design agreed with the owner before any training; the GPU has nothing agreed after the test (hibernate).
- Blocking: nothing. Owner's decisions pending: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
