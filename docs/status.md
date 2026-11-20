# Status

- Stage: D6, the VLA. Expert pilot recorded (#125: 1,000 episodes, 44,077 steps). SFT done (#127): Qwen3.5-4B + LoRA on the expert's words, step-3200 checkpoint (dev accuracy 91.0%), **val success 67.5% (27 / 40)** vs 0 / 40 for the untuned base model (p 1.5e-8). Running from main (`data/tmp/queue_d6_dagger1.sh`): DAgger round 1 (#128): the SFT model flies 200 train episodes and the expert labels them, then one epoch from the SFT adapter, then val flights paired with SFT.
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54). D2 test night Acc_img 55.30 with thermal (RGB only 29.35). D3 tracked 5 s: val 61.80, test 96.23; 0.81 s to lock. D4 right lock: AirSim 80.0%, Isaac 36%. D5 test success 82.5% (search + track 52.5%, low light 78.8%). D6 SFT val 67.5%. All in [results.md](results.md) and the notebook.
- Open: nothing; DAgger's results go to #128.
- Next: DAgger round 1 result and the round-2 rule (#128), RL (#129), the action-head variant (#130, research first, owner 2026-11-20), test (#131).
- Blocking: nothing. Owner's decisions pending: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
