# Video Phase — Plan for Jan 10, 2027

**Team for this phase:** Rahul + Bhoomi · **Deadline:** Sun 10 Jan 2027 · **Start:** Thu 24 Dec 2026

**Goal:** upload a video → Trust Score + verdict + timeline of fake-score + heatmaps of the most suspicious frames. Train on FaceForensics++ (FF++), test on Celeb-DF v2 (unseen).

---

## 1. Split of work

| | **Rahul — Model & pipeline** | **Bhoomi — Data & app** |
|---|---|---|
| Owns | Frame/face extraction, scoring, training, evaluation, calibration | Datasets, splits, data cards, Video tab, timeline, demo, summary |
| Files | `prototype/video_frames.py`, `prototype/video_detector.py`, `prototype/train_video.py`, `prototype/eval_video.py`, `kaggle/video_extract/` | `prototype/video_data.py`, `prototype/video_ui.py` (called from `app.py`), `docs/data_cards/`, `docs/Phase2_Summary.md` |
| Output others use | `analyze_video(path) -> VideoResult` | Splits CSV, face-crop folders, Video tab |

**The contract between you two** (agree on this on Day 1, then work independently):

```python
# prototype/video_detector.py  (Rahul)
@dataclass
class VideoResult:
    video_score: int            # 0-100 Trust Score (100 = authentic)
    p_fake: float               # video-level probability of fake
    verdict: str                # Likely Authentic / Needs Human Review / Likely Manipulated
    times: list[float]          # second of each sampled frame
    frame_p_fake: list[float]   # per-frame fake probability
    top_frames: list[tuple]     # (time, face_crop_PIL, heatmap_overlay_PIL), most suspicious first
    notes: list[str]            # plain-language explanation lines

def analyze_video(path: str) -> VideoResult: ...
```

Bhoomi builds the UI against a **dummy `analyze_video`** (returns fake numbers) until Rahul's real one is ready. So neither of you waits for the other.

`splits.csv` columns (Bhoomi produces, Rahul reads): `video_id, source_id, dataset, label, split, crop_dir` where `label` is 0 real / 1 fake and `split` is train / val / test. **`source_id` is the original real video a fake was made from. Split by `source_id`: a real video and every fake made from it go in the same split** (FF++ fakes are built from its real videos, so splitting only by `video_id` leaks).

---

## 2. Day-by-day schedule

### Dec 24–26 · Setup
**Rahul**
- [x] Face detector = **OpenCV YuNet** (0.3 MB ONNX, no PyTorch pin). `opencv-python-headless` added to `prototype/requirements.txt`. Do NOT use facenet-pytorch (pins an old PyTorch) or mediapipe (large).
- [x] Write `video_frames.py`: `extract_faces(path, fps=2, max_frames=30) -> list[(time, face_PIL)]`. Open with OpenCV, sample frames, detect largest face, crop with margin, skip frames with no face.
- [ ] Test on 2–3 videos; fix videos with no face / many faces.

**Bhoomi**
- [ ] **Today:** fill the FF++ and Celeb-DF v2 request forms (use college email and ID). Also check DF40.
- [ ] Collect 10–20 short clips as a **fallback and demo set**: real clips (own phone videos, YouTube interviews) and fake clips (any face-swap or AI-video samples). Put in `prototype/test_videos/real` and `.../fake`.
- [ ] Write the data-card template (name, source, license, #videos, #frames, split rule, compression, known problems).
- [ ] Write the `VideoResult` dummy and a Video-tab skeleton: upload box, spinner, score, verdict.

**Done when:** `python video_frames.py clip.mp4` gives a folder of face crops; the Video tab shows dummy results.

### Dec 27–30 · Baseline + data
**Rahul**
- [ ] `video_detector.py` v0: face crops → **one 224×224 crop per frame** through `ClipEncoder.encode` + the v3 head (do NOT call `Detector.analyze()`: it cuts 10 patches per image, about 300 CLIP runs per video) → per-frame p_fake → mean → video score. **No retraining.** If no face is found, fall back to whole-frame crops and say so in the notes (covers fully AI-generated video, which FF++/Celeb-DF do not). This is baseline row 1.
- [ ] Run it on the fallback clips; note what happens.

**Bhoomi**
- [ ] If FF++/Celeb-DF arrived: download a **subset** (FF++ c23: about 100 real + 100 fake from 2–3 methods; Celeb-DF: about 50 real + 50 fake). If not arrived by **Dec 28**, switch to a public Kaggle/HF video-deepfake set and say so in the data card.
- [ ] Run Rahul's `extract_faces` over the data → `crops/<dataset>/<video_id>/*.jpg`.
- [ ] Make `splits.csv`, **split by video, never by frame**. Keep Celeb-DF as test only.
- [ ] Replace the dummy in the Video tab with Rahul's v0.

**Done when:** baseline works end to end in the app; `splits.csv` exists.

### Dec 31 – Jan 3 · Training
**Rahul**
- [ ] `kaggle/video_extract/`: copy the pattern from `kaggle/extract/extract.py`. Extract CLIP features for all crops and save as `.npz` (features, label, video_id).
- [ ] `train_video.py`: logistic-regression head on FF++ train, pick settings on val. Add **video-compression augmentation** (re-encode H.264 at random CRF) if time allows. Save `weights/video_head.npz` + `.json`.
- [ ] Frame-level AUC on FF++ val.

**Bhoomi**
- [ ] Finish data cards for both datasets (`docs/data_cards/`).
- [ ] Timeline chart: x = time, y = fake probability, line at 0.5, shaded suspicious spans (matplotlib or `st.line_chart`).
- [ ] Gallery of top suspicious frames (face crop + heatmap using `trust.heatmap_overlay`).

**Done when:** `video_head.npz` exists and gives frame AUC above the baseline on val; timeline and gallery render with dummy data.

### Jan 4–6 · Evaluation + freeze
**Rahul**
- [ ] `eval_video.py`: aggregators = mean, max, top-20% mean. Report **frame-level and video-level AUC and accuracy** on FF++ test (seen) and Celeb-DF (unseen), for both the baseline and the trained head.
- [ ] **Calibration (Jan 4–6):** fit Platt scaling (a, b) and the verdict bands (p_real, p_ai) on the **val split**, same method as `calibrate_v3.py`. Choose aggregator and thresholds on **val only**. Without this the Trust Score means nothing.
- [ ] Wire the final model into `analyze_video`. **Freeze the model on Jan 6.** After this, no retraining.

**Bhoomi**
- [ ] Hook the final `analyze_video` into the Video tab (score, verdict, timeline, top-frame gallery, explanation lines).
- [ ] Test with 10+ of your own clips (short, long, no-face, many-face, phone video). List the failures in a file for Rahul.

**Done when:** results table is filled; app runs on real clips.

### Jan 7–9 · Polish
**Rahul**
- [ ] Fix the bugs Bhoomi lists. Handle: no face found (clear message), very long video (cap frames), big file (size limit).
- [ ] Fill the Phase 2 table in `PROJECT_ROADMAP.md` (section 9).

**Bhoomi**
- [ ] Write `docs/Phase2_Summary.md` (one page: what we built, datasets, results table, honest limits).
- [ ] Rehearse the full demo twice: one real clip, one fake clip, one failure case.
- [ ] Update the roadmap weekly log and status.

### Jan 10 · Deadline
- [ ] Demo live. Both of you can answer questions on both halves.

---

## 3. Results table to fill (goes in roadmap + summary)

| Model | Aggregation | FF++ test, video AUC (seen) | Celeb-DF, video AUC (unseen) |
|---|---|---|---|
| Phase 1 v3, no retraining | mean / max / top-20% | — | — |
| CLIP + head on FF++ face crops | mean / max / top-20% | — | — |

---

## 4. Rules

1. Split by **video**, never by frame.
2. Always report seen **and** unseen results.
3. Choose thresholds on **val**, never test.
4. Write failures down too, with the reason.
5. Same processing for real and fake videos (same resolution, fps, compression), or the model learns the processing instead of the fake.

## 5. Risks

| Risk | If it happens |
|---|---|
| Fully AI-generated video (Sora, Veo, Gemini) | Not covered by FF++/Celeb-DF. Whole-frame fallback scoring; test on 5–10 AI clips and report it as a limitation, not a claim |
| Dataset approval is late | Dec 28 cutoff → use the public fallback set, say so in the data card |
| Kaggle quota or session limit | Fewer videos and frames (1 fps, 30 frames max); keep the subset small |
| Trained head is not better than baseline | Report it honestly; the baseline + app still works for the demo |
| Compression ruins accuracy | Report as a limitation; add compression augmentation only if time allows |
| Only one of you is free on a day | The Dec 28 and Jan 6 milestones come first; move everything else |

## 6. Git routine

**Never push half-built video code to `main`: the live Streamlit app redeploys on every push to `main`.** Rahul works on branch `rahul-video`, Bhoomi on `bhoomi-video`. Push to your own branch often; open a pull request into `main` only when your part works and the image app still runs. Edit only your own files. Shared files (`app.py`, `prototype/requirements.txt`, `PROJECT_ROADMAP.md`) get small edits.
