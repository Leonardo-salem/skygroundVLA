# Status

- Stage: D6, the VLA (2026-11-19). Privileged expert, action space (ten words as speeds, 8 m/s at 40 m), recorder, data reader, action answers and the VLA agent merged (#132, #134); the expert scores 20 / 20 on D5's val episodes. Running from main at ea04370 (`data/tmp/queue_d6_stage2_sft.sh`): the pilot's stage 2 (#125, about 1,000 expert episodes), then the SFT smoke and run (#127, stop rule at step 800), then the SFT model and the untuned base model flown on val twice each, scored together.
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54). D2 test night Acc_img 55.30 with thermal (RGB only 29.35). D3 tracked 5 s: val 61.80, test 96.23; 0.81 s to lock. D4 right lock: AirSim 80.0%, Isaac 36%. D5 test success 82.5% (search + track 52.5%, low light 78.8%). All in [results.md](results.md) and the notebook.
- Open: nothing; the queue's results go to #125 and #127.
- Next: SFT val result, then DAgger (#128), RL (#129), the velocity variant (#130), test (#131).
- Blocking: nothing. Owner's decisions pending: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
