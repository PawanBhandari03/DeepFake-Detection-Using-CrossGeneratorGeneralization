# Phase 2 summary: video (provisional)

**Status on 2 Jan 2027:** the pipeline works end to end and a trained model exists, but it is not
frozen or calibrated yet (due 6 Jan). Numbers below are real, measured results, not placeholders —
but they will change once calibration and the crop-margin fix (see Honest limits) are done. Treat
this as a progress report, not the final Phase 2 result.

## What we built
Upload a video, get a Trust Score (0–100), a verdict, a timeline of the fake probability, heatmaps of
the most suspicious frames, and plain-language notes.

1. **Frame and face extraction** (`prototype/video_frames.py`): 2 frames per second, at most 30 per
   video, largest face cropped with margin (OpenCV YuNet). If no face is found, whole frames are used
   instead (for fully AI-generated video).
2. **Scoring** (`prototype/video_detector.py`): one 224×224 crop per frame goes through CLIP and a
   classifier head. Frame scores are combined into one video score (mean, max or top-20% mean).
3. **Data tooling** (`prototype/video_data.py`): builds `splits.csv` and the crop folders. Splits
   follow `source_id`, so a real video and every fake made from it stay in the same split.
4. **Video tab** (`prototype/video_ui.py`): upload, Trust Score card, timeline, gallery, model picker.
5. **Training and evaluation** (`train_video.py`, `eval_video.py`): versioned video heads, evaluated
   on seen and unseen datasets.

## Datasets
| Dataset | Role | Status |
|---|---|---|
| FaceForensics++ (c23) | train / val / test (seen) | ready-made crops via Kaggle `dfds-mtcnn`, plus a small raw sample run through our own extractor to confirm it works end to end |
| Celeb-DF v2 | test only (unseen) | official release downloaded and verified (9,952,957,051 bytes); 518-video official test list extracted |
| Own clips (`local`) | demo and failure testing only | see `docs/data_cards/local_clips.md`; 5 real + 5 AI-generated clips tested 2 Jan |

## Results (`video_head_v1`, provisional — not yet calibrated)
| Model | Aggregation | FF++ test, video AUC (seen) | Celeb-DF, video AUC (unseen) |
|---|---|---|---|
| Phase 1 v3, no retraining | mean / max / top-20% | 0.75 | 0.61 |
| CLIP + head on FF++ face crops (`video_head_v1`) | top-20% mean | **0.93** | **0.79** (on the dataset's own crops) / **0.66** (through the live app, same 120 videos) |

The gap between 0.79 and 0.66 is real and tracked below, not an error in the table.

## Honest limits
- **The app's live face crop does not yet match the training crop closely enough.** Testing our own
  10 clips on 2 Jan found the model over-flags real footage through the app: a 60-second clip, a
  many-face clip and a no-face clip were all wrongly called "Likely Manipulated". Rahul is narrowing
  the crop margin to match training; it has already moved the Celeb-DF app score from 0.57 to 0.66.
  Not fixed as of this summary.
- **Fully AI-generated video is under-caught.** Of 5 Gemini clips tested, 3 were wrongly called
  "Likely Authentic". `video_head_v1` is trained to catch face-swaps, not fully synthetic video; a v2
  model trained with AI clips is planned to address this.
- **Heavy compression lowers accuracy** (expected, not yet separately measured for video).
- **Test clips from different devices for real and fake can teach a model the device instead of the
  fake** — a known risk we designed around (same processing for both), not yet a measured problem.

## What is still to come (before 10 Jan)
- Calibration and threshold choice on validation data, then the model frozen (6 Jan).
- Re-test the frozen model on the same 10 own clips and update the failure log.
- Final results table and demo rehearsal.

## Failures found while testing
See [Video_Test_Failures.md](Video_Test_Failures.md).
