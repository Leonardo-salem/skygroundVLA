# Status

- Stage: D4 Simulators passed (2026-11-13): AirSim in real time (right lock 80% with the D3 model) and Isaac Sim + PX4 (owner accepted below real time; right lock 36% in the realistic car park). Next: D5, find, confirm, follow in simulation.
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54). D2 test night Acc_img 55.30 with thermal (RGB only 29.35). D3 tracked 5 s: val 61.80 (busy dusk road), test 96.23 (quiet day road); 0.81 s to lock. D4 right lock: AirSim 80.0%, Isaac 36% (exploratory). All in [results.md](results.md) and the notebook.
- Open: no PR, no branch.
- Next: D5's plan items as issues (scenario suite, controller, agent loop, untuned baseline), then the first episodes in AirSim.
- Blocking: nothing. Owner's decisions pending: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
