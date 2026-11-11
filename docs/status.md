# Status

- Stage: D3 passed (2026-11-11): on recorded M3OT drone video, the M3OT LoRA (RGB + thermal) locks onto the vehicle a sentence names and SAM 2.1 tiny follows it; every answer carries a confidence, and below 0.7048 the operator is asked. The GPU is idle: nothing queued.
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54), 3.0 s per question. D2 test night Acc_img 55.30 with thermal (RGB only 29.35), 0.78 s. D3 tracked 5 s: val (busy dusk road) 61.80, test (quiet day road) 96.23; confidence AURC 27.3 on val (random 36.7); 0.81 s from sentence to tracked box. All in [results.md](results.md).
- Open: no PR, no branch.
- Next: D4 (simulators, AirSim first): the DroneCATS release check, then the headless AirSim setup, no GPU training.
- Blocking: the root disk has 14 GB free, under the 20 GB floor; the 31 GB outside this repo (uv cache 18 GB, Hugging Face cache 13 GB) is the owner's to clear. The data volume has 81 GB free. Owner's decisions pending: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
