# Data and checkpoints

Everything lives on the volume mounted at `data/` (not in git). Sizes as downloaded.

| Name | What | Source | Licence | Location | Size |
|---|---|---|---|---|---|
| RefDrone | referring expressions on drone images (one, several or no target); train / val / test json, test also as base64 tsv. Loader splits: official train divided by video sequence into train (175 sequences, 5,577 images, 11,211 expressions, 626 no-target) and dev (30 sequences, 830 images listed in `skyground_vla/data/refdrone_dev.txt`, 1,811 expressions, 57 no-target); val (7 no-target, all with empty captions) and test as published | huggingface.co/datasets/sunzc-sunny/RefDrone | CC BY 4.0 | `data/refdrone/annotations` | 0.9 GB |
| VisDrone2019-DET | the images RefDrone uses (8,629) | huggingface.co/datasets/Voxel51/VisDrone2019-DET | CC BY-NC-SA 3.0 (research only) | `data/refdrone/visdrone/data` | 2.1 GB |
| DroneVehicle | 28,439 aerial RGB-infrared pairs with oriented vehicle boxes, RGB and infrared labelled separately. The mirror's train.zip matches its published SHA-256 but has 37 pairs with bad CRCs. `scripts/prepare_dronevehicle.py` writes 640 x 512 crops (`cropped/`) and `manifest.jsonl` (28,330 pairs: train 17,953, val 1,454, test 8,923; infrared boxes, RGB brightness and illumination group); the 109 excluded pairs (damaged, or val / test near-duplicates of train) are listed in `skyground_vla/data/dronevehicle_excluded.txt` | huggingface.co/datasets/McCheng/DroneVehicle (mirror of github.com/VisDrone/DroneVehicle) | not stated | `data/dronevehicle` | 14 GB zips, 14 GB extracted, 6.9 GB crops |
| DVRef (ours, D2) | referring expressions generated from DroneVehicle's infrared labels on the cropped RGB-infrared pairs (`skyground_vla/data/dvref.py`, `scripts/make_dvref.py`): train 33,647, val 2,785, test 16,503; types: only object of a class, all of a class, class in a half or quadrant, extreme, closest to a unique landmark, no target; illumination per pair | generated here | follows DroneVehicle (not stated) | `data/dvref` | 30 MB |
| NGDINO checkpoints | RefDrone's published models (T, B, 5 and 50 epochs) | huggingface.co/sunzc-sunny/ngdino | not stated | `data/ngdino` | 13 GB |
| RefDrone code | the benchmark's MMDetection code, for reference | github.com/sunzc-sunny/refdrone @ 86314ec | see repo | `data/refdrone-code` | 42 MB |
| Qwen/Qwen3.5-4B | base model | huggingface.co, revision in `skyground_vla/__init__.py` | Qwen licence | `data/hf` | about 9 GB |
| Run outputs | checkpoints, predictions and logs of every run; `runs/<name>` links here (moved from the root disk 2026-11-11, #70) | this repo | ours | `data/runs` | 11 GB (2026-11-11) |
| thermoground adapters | trained LoRA adapters (S2, fast model, ...) | thermoground v1.0-phase1 | same as thermoground | `~/thermoground/data/backup_adapters` (read only) | 1.8 GB |
