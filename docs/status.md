# Status

- Stage: D6, the VLA. The word baseline is finished and passes. Test success 82.5% (132 / 160, #131) vs NAVER's 31.2%, tied with D5's modular agent (13 / 13, p 1) but with no operator help. Steps on val: SFT 67.5%, + DAgger 95.0% (round 2 92.5%), RL not run (owner). Final model `runs/d6_dagger1/last`.
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54). D2 test night Acc_img 55.30 with thermal (RGB only 29.35). D3 tracked 5 s: val 61.80, test 96.23; 0.81 s to lock. D4 right lock: AirSim 80.0%, Isaac 36%. D5 test success 82.5%. D6 test success 82.5% (search + track 57.5%, daylight approach 65%: wrong parked car), 0.26 s per decision, 8.7 GB. All in [results.md](results.md) and the notebook.
- Open: nothing.
- Next: the action-head design with the owner, question by question, in the next session (#130; postponed by the owner until they have read the guide page and the research notes). Research done: candidates A query tokens + MLP, B flow-matching expert, C box and visibility heads; leaning A + C. First question: build for our suite or for DroneCATS (released 2026-11-20, `data/dronecats`). The GPU has nothing agreed: hibernate the VM.
- Blocking: nothing. Owner's decisions pending: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
