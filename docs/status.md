# Status

- Stage: Phase 2 D1 (RefDrone). LoRA run on 2x-upscaled images (#27) at step ~510 of 1,400 on 2026-10-18 20:09; checkpoints every 200 steps (`runs/d1_lora_2x/step-*`, resumable state in `runs/d1_lora_2x/last`). VM paused by the owner to continue the following week.
- Best val numbers (F1_inst / Acc_inst / F1_img / Acc_img): LoRA 1x (#13) 50.42 / 33.77 / 40.07 / 25.42 (full val); #27 at step 400, 400-expression subset: 50.92 / 34.19 / 33.75 / 20.50 (#13 on the same subset: 47.52 / 31.27 / 36.29 / 22.75). Bar: NGDINO-B test 72.51 / 57.22 / 57.84 / 42.54.
- Open: no PR. To resume: `nohup runs/d1_lora_2x.sh > /dev/null 2>&1 &` (continues from the last checkpoint with --resume, then scores the full val and dev), then `runs/d1_zs_dev.sh` (#14). ~12 h of training and ~3 h of evals left.
- Next: step-800 rule of #27 (val-subset F1_inst >= 50.99); if the final run does not reach the bar, LoRA on the vision encoder; the image-level gap (multi-target answers) needs its own look.
- Blocking: nothing.
