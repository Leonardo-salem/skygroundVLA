# Status

- Stage: D2 passed (2026-11-11): on DVRef test, RGB + thermal more than doubles night image-level accuracy over RGB only (29.35 -> 55.30, McNemar p 6e-229). The baseline set is complete; every reference number, its predictions folder and how to compare against it are in [results.md](results.md). The GPU is idle: nothing queued.
- Best numbers: D1 test 71.72 / 56.17 / 59.71 / 44.09 (NGDINO-B 72.51 / 57.22 / 57.84 / 42.54), 3.0 s per question at batch 1. D2 test, final model (RGB + thermal): 82.00 / 69.88 / 77.26 / 64.32, night Acc_img 55.30 (RGB only 29.35), 0.78 s per question.
- Open: no PR, no branch.
- Next: D1 and D2 results on the guide page (#18, #41), then the milestone tags; then D3 (find and track on recorded RGB-thermal video), starting with the data check (VTUAV size and licence), no GPU.
- Blocking: nothing. Owner's decisions pending from the 2026-11-10 research scan: DVGBench eval of the D1 model, target geolocation in D3 / D5, release timing and licence if the repo goes public.
