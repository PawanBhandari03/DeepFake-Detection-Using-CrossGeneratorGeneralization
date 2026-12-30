# Data hand-off: Bhoomi -> Rahul (2026-12-29)

Branch with the files: `bhoomi-video` (read the files from GitHub; nothing needs to be merged).

## What is ready
- `docs/data_cards/splits.csv`: video_id, source_id, dataset, label (0 real / 1 fake), split, crop_dir.
- Crops: Kaggle dataset `omkarpphadtare/dfds-mtcnn` (add as a notebook input). `crop_dir` is relative to `/kaggle/input/dfds-mtcnn/`; each folder has frame_00.jpg ... frame_19.jpg (MTCNN, 224x224).
- Data cards: `docs/data_cards/ffpp.md`, `celebdf.md`. Comparison of datasets: `docs/Dataset_Selection.md`.

## Checked (2026-12-29)
- All 3,990 `crop_dir` rows exist on Kaggle, each with exactly 20 frames; real/fake folder matches `label`; no Kaggle folder is missing from the splits (`check_no_leak` also passes).
- 20 random crops (5 per dataset/label) looked at by eye: all were clear faces.
- No-face share, YuNet on 120 sampled frames per group: FF++ real 0.8%, FF++ fake 4.2%, Celeb-DF real 1.7%, Celeb-DF fake 2.5% (a sample, nothing removed).

## Split counts (videos)
| dataset | split | real | fake |
|---|---|---|---|
| ffpp | train | 686 | 1,270 |
| ffpp | val | 165 | 264 |
| ffpp | test | 149 | 266 |
| celebdf | test | 890 | 300 |

## Rules
1. Train only on `dataset == ffpp, split == train`; choose settings and thresholds on `ffpp val`.
2. Celeb-DF is test only: never train on it, never pick thresholds with it.
3. Report AUC (Celeb-DF crops have 890 real vs 300 fake) and results per FF++ method.
4. These are MTCNN crops (20 frames per video), not `video_frames.py` (YuNet, 2 fps, max 30). Decide which one the video head uses; the Video tab must use the same.

## Open points
- Extractor decision (needed before the full official Celeb-DF test crops are cut).
- Not done: no model has been run on these crops. The Phase 1 baseline on them is the first run.
- Official Celeb-DF v2 zip is downloading (for the full test later); the Kaggle crops cover the demo.
