# Status

- Stage: D4 Simulators. D4a (AirSim 1.8.1) passed 2026-11-11: real time headless, the D3 model in the loop, recorded (right lock 80%). D4b (Isaac Sim 5.1 + Pegasus + PX4 1.14.3) works end to end, with a PX4 flight over Rivermark's car park, the model answering through `skyground_vla.serve`, and the flight recorded, but it misses the real-time requirement in the city scene (0.33x with a 30 fps camera; empty world 1.09x). The GPU is idle: nothing queued.
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54). D2 test night Acc_img 55.30 with thermal (RGB only 29.35). D3 tracked 5 s: val 61.80 (busy dusk road), test 96.23 (quiet day road); 0.81 s to lock. D4 right lock: AirSim 80.0%, Isaac 36% (exploratory). All in [results.md](results.md) and the notebook.
- Open: PR #106 (D4b code and docs) until CI passes; branch feat/d4b-isaac.
- Next: the owner's decision on #101 (accept below real time for Isaac Sim, require it with a lighter scene, or optimise rendering first); then close D4 and start D5 (find, confirm, follow in simulation).
- Blocking: the owner's decision on the D4b real-time requirement (three changes failed; stop rule). Also pending: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
