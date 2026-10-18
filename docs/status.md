# Status

- Stage: Phase 2 D1 (RefDrone). Zero-shot, the first LoRA run (#13) and the resolution probe (#15) done; the LoRA run on 2x-upscaled images (#27) running since 2026-10-18 12:36 (~21 h with evals).
- Best val numbers (F1_inst / Acc_inst / F1_img / Acc_img): LoRA 1x (#13) 50.42 / 33.77 / 40.07 / 25.42; zero-shot 39.99 / 24.99 / 36.14 / 22.06. Bar: NGDINO-B test 72.51 / 57.22 / 57.84 / 42.54.
- Open: no PR. GPU queue (detached, `data/tmp/queue_d1_2x.sh`): #27, then zero-shot on the sequence-based dev split (#14).
- Next: #27 judged at step 800 against #13 (rule in #27); if it does not reach the bar, LoRA on the vision encoder; the image-level gap (multi-target expressions) needs its own look.
- Blocking: nothing.
