# Status

- Stage: D6, the VLA. SFT (#127) val success 67.5% (27 / 40); DAgger round 1 (#128) 95.0% (38 / 40). DAgger round 2 is training again from step 1,000 after the VM stopped (no balance) and then flies val (`data/tmp/queue_d6_dagger2b.sh`); `data/tmp/queue_d6_rl.sh` follows on its own: it picks the round RL starts from (#128 rule 3), runs the RL smoke test, 12 GRPO iterations (#129, about 13 h) and the RL model's val flights.
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54). D2 test night Acc_img 55.30 with thermal (RGB only 29.35). D3 tracked 5 s: val 61.80, test 96.23; 0.81 s to lock. D4 right lock: AirSim 80.0%, Isaac 36%. D5 test success 82.5% (search + track 52.5%, low light 78.8%). D6 val: SFT 67.5%, + DAgger 95.0%. All in [results.md](results.md) and the notebook.
- Open: nothing (the RL code, #145, is merged).
- Next: round 2's val result (#128, about 17:45 UTC 2026-11-21), RL's smoke and iteration 1 (rules 1 and 2 of #129), RL's val result (about 09:00 UTC 2026-11-22), then the action-head research (#130) and D6's test (#131).
- Blocking: nothing. Owner's decisions pending: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
