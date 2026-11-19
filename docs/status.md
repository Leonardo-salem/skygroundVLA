# Status

- Stage: D5 Find, confirm, follow passed (2026-11-15): the modular agent (D3 grounding, operator below 0.6823, CSRT tracker, tilt-corrected follow controller) succeeds on 82.5% of 160 test flights in AirSimNH (untuned Qwen3.5-4B with direct actions: 0%, McNemar p 3.7e-40). Next: D6, the VLA (SFT on expert demonstrations, + DAgger, + RL; words, then velocities).
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54). D2 test night Acc_img 55.30 with thermal (RGB only 29.35). D3 tracked 5 s: val 61.80, test 96.23; 0.81 s to lock. D4 right lock: AirSim 80.0%, Isaac 36%. D5 test success 82.5% (search + track 52.5%, low light 78.8%). All in [results.md](results.md) and the notebook.
- Open: `feat/d6-expert` (D6's action space, privileged expert, recorder, train split; #124).
- Next: the staged pilot (#125): 10 expert episodes per task, checked end to end (videos, data reader, a training smoke, the smoke model flown), then the rest of about 1,000.
- Blocking: nothing. Owner's decisions pending: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
