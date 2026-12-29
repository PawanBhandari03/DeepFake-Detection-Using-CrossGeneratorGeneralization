# Dataset selection for the video phase (verified 2026-12-29)

Verification is automated: `python kaggle/inspect_video_datasets.py <owner/slug> ...` reads Kaggle's public metadata and
file listings (no login, no download) and writes `docs/data_cards/verification.json`. Numbers below come from that file
unless marked "not inspected".

## Why only one dataset seemed visible
The Kaggle pages are rendered by JavaScript, so a plain page fetch returns only the title. The public API
(`/api/v1/datasets/view`, `/list`, `/download/<file>`) answers without login and shows all three datasets.

## Verified datasets
| Dataset | Content | Size | Videos | Real / fake | Licence on Kaggle | Verdict |
|---|---|---|---|---|---|---|
| `omkarpphadtare/dfds-mtcnn` | 20 MTCNN face crops (224x224) per video, FF++ c23 + Celeb-DF v2, metadata csv | 0.95 GB | 3,990 | 1,890 / 2,100 | MIT | **Use: FF++ train/val/test and Celeb-DF test crops** |
| `omkarpphadtare/dataset-dfds` | same idea, Haar-cascade crops, 18 videos dropped | 1.07 GB | 3,972 | 1,880 / 2,092 | Unknown | Not used: older extractor, unknown licence, no extra data |
| `xdxd003/ff-c23` | FF++ c23 full videos (original + 6 methods x 1,000) | 17.9 GB | 7,000 | 1,000 / 6,000 | Other (FF++ terms) | **Use later** for demo clips and a bigger FF++ train set; not downloaded |
| `reubensuju/celeb-df-v2` | Celeb-DF v2 full videos + official test list | 10.2 GB | 6,529 | 890 / 5,639 | Unknown | **Use as fallback for the full Celeb-DF test** if the official Drive copy does not arrive; third-party copy, not downloaded |
| `itamargr/dfdc-faces-of-the-train-sample` | DFDC face PNGs, over 120,000 files | 4.1 GB | not counted | not counted | Open Database | Optional third generator; listing stopped at the page cap, so counts are not verified |

Found by search but not inspected: `gradientvoyager/faceforensics-c23-extracted-faces-100k` (2.65 GB, CC BY-NC-SA),
`adham7elmy/faceforencispp-extracted-frames` (14.4 GB), `sanikatiwarekar/deep-fake-detection-dfd-entire-original-dataset` (24 GB).
The official DFDC videos are a Kaggle competition (login and rule acceptance needed): not checked.

## Celeb-DF v2 is available
- Inside `dfds-mtcnn` as crops: 590 Celeb-real, 300 YouTube-real, 300 of the 5,639 Celeb-synthesis fakes (confirmed from its metadata csv, not assumed).
- As full videos in `reubensuju/celeb-df-v2`: 6,529 mp4 (5,639 fake), matching the Celeb-DF paper.
- Official copy: Pawan's approved Drive link.

## Selected combination
1. **Train / val / test on seen generators:** FF++ c23 crops from `dfds-mtcnn` (2,800 videos).
2. **Unseen test:** Celeb-DF v2 crops from the same file (1,190 videos), same extractor as training. Later: the full 5,639 fakes.
3. Why: both are standard benchmarks, small enough for a Kaggle notebook, free of approval, and processed by one pipeline, so real and fake are treated alike.

## Caveats (also in the data cards)
- Crops are MTCNN 20 frames, not the project's YuNet 2 fps / 30 frames. The video head is trained on these crops, so the same extractor must be used at demo time or the score shifts.
- Non-face crops: YuNet found no face in 0.8% (FF++ real), 4.2% (FF++ fake), 1.7% (Celeb real), 2.5% (Celeb fake) of 120 sampled frames each. Not removed.
- Celeb-DF crop set has 890 real / 300 fake: report AUC, not only accuracy.
- Third-party mirrors, not verified byte for byte.

## splits.csv
`docs/data_cards/splits.csv` (and `data/video/splits.csv`, which is gitignored) is built by
`python prototype/video_data.py ready --ready-meta metadata_mtcnn.csv`. Columns: video_id, source_id, dataset, label, split, crop_dir.

| dataset | split | real | fake |
|---|---|---|---|
| ffpp | train | 686 | 1,270 |
| ffpp | val | 165 | 264 |
| ffpp | test | 149 | 266 |
| celebdf | test | 890 | 300 |

## Next steps for training (Rahul)
1. Kaggle notebook: add input `omkarpphadtare/dfds-mtcnn`; `crop_dir` is relative to `/kaggle/input/dfds-mtcnn/`.
2. Train the video head on `dataset == ffpp, split == train`; choose thresholds on `ffpp val`.
3. Evaluate on `ffpp test` (seen) and `celebdf test` (unseen); report AUC and per-method results.
4. Compare with the Phase 1 image model on the same crops.
