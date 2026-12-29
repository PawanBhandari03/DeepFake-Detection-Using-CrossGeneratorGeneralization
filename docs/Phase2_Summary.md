# Phase 2 summary: video (draft)

**Status on 28 Dec 2026:** baseline works end to end. Trained video model and the final results are still to come. Numbers marked `—` are not measured yet.

## What we built
Upload a video, get a Trust Score (0–100), a verdict, a timeline of the fake probability, heatmaps of the most suspicious frames, and plain-language notes.

1. **Frame and face extraction** (`prototype/video_frames.py`): 2 frames per second, at most 30 per video, largest face cropped with margin (OpenCV YuNet). If no face is found, whole frames are used instead (for fully AI-generated video).
2. **Scoring** (`prototype/video_detector.py`): one 224×224 crop per frame goes through CLIP and a classifier head. Frame scores are combined into one video score (mean, max or top-20% mean).
3. **Data tooling** (`prototype/video_data.py`): builds `splits.csv` and the crop folders. Splits follow `source_id`, so a real video and every fake made from it stay in the same split.
4. **Video tab** (`prototype/video_ui.py`): upload, Trust Score card, timeline, gallery, model picker.
5. **Training and evaluation** (`train_video.py`, `eval_video.py`): versioned video heads, evaluated on seen and unseen datasets.

## Datasets
| Dataset | Role | Status |
|---|---|---|
| FaceForensics++ (c23) | train / val / test (seen) | access requested, not yet received |
| Celeb-DF v2 | test only (unseen) | access requested, not yet received |
| Own clips (`local`) | demo and failure testing only | see `docs/data_cards/local_clips.md` |

## Results
| Model | Aggregation | FF++ test, video AUC (seen) | Celeb-DF, video AUC (unseen) |
|---|---|---|---|
| Phase 1 v3, no retraining | mean / max / top-20% | — | — |
| CLIP + head on FF++ face crops | mean / max / top-20% | — | — |

The Phase 1 image model was trained on AI-generated images, not face-swaps, so its video AUC may be close to guessing. That is the expected "before" result.

## Honest limits
- Not measured yet on FF++ or Celeb-DF; no claim is made until the table above is filled.
- Heavy compression lowers accuracy.
- A fully AI-generated video often has no face; the whole-frame fallback is a weaker signal and is reported as a limitation.
- Test clips from different devices for real and fake can teach a model the device instead of the fake.

## Failures found while testing
See [Video_Test_Failures.md](Video_Test_Failures.md).
