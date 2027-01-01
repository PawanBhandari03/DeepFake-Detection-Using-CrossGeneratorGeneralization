# Video Phase: Where We Are (30 Dec 2026)

**For:** Rahul and Bhoomi. **Deadline:** 10 Jan 2027 (11 days left). **Written in simple words on purpose.**

---

## 1. The goal in one line

Upload a video of a person → the app gives **one Trust Score**, a **timeline** of which moments look fake, and **heatmaps** on the most suspicious frames.
We train on **FaceForensics++ (FF++)** and test on **Celeb-DF v2**, which the model never saw. That "never saw" test is the real proof.

## 2. The plan and where we are

| Plan block | Dates | Status |
|---|---|---|
| Setup: face detector, frame extraction, Video tab skeleton | 24–26 Dec | Done |
| Baseline and data: detector v0, `splits.csv`, baseline on clips | 27–30 Dec | Done |
| Training: features on Kaggle, train the head | 31 Dec – 3 Jan | **Mostly done, one day early** (model v1 exists) |
| Evaluation, calibration, freeze the model | 4–6 Jan | Not started (scripts ready) |
| Polish, summary, demo rehearsal | 7–9 Jan | Partly (caution note done) |
| Deadline | 10 Jan | |

**We match the plan.** There is one real problem (section 6).

## 3. Who does what (so nobody repeats work)

| | Rahul | Bhoomi |
|---|---|---|
| Job | The **model**: face extraction code, training, evaluation, calibration | The **data and app**: datasets, splits, data cards, testing clips, summary |
| Done | `video_frames.py`, `video_detector.py`, `train_video.py`, `eval_video.py`, Kaggle job, **`video_head_v1`**, Video tab model picker | `splits.csv`, data cards, dataset checks on Kaggle, hand-off note, edge-case tests |
| Not hers | Training | Training (do **not** train a second model) |

Her own hand-off note says "Next steps for training (Rahul)". Her tracker line "Train CLIP + classifier on FF++ face crops" is **already done by Rahul** (v1) and only needs to be ticked.

## 4. The confusion about "crops": who did what

This is the point that caused the most mixing-up.

- **Nobody on our team cut the training crops.** The crops come from a public Kaggle dataset, `omkarpphadtare/dfds-mtcnn`, made by its uploader with **MTCNN**. 20 frames per video, very tight on the face.
- **Bhoomi did not run a face detector.** She *checked* those crops (all 3,990 folders exist, 20 frames each, labels match, 20 looked at by eye) and built `splits.csv` from them. That is a data-checking job, not cropping.
- **Rahul's Kaggle job did not detect faces either.** It only turned the existing crops into CLIP numbers (features) and trained on them.
- **Our app uses a different face detector: YuNet** (Rahul's `video_frames.py`), which makes **wider** crops.

So when Bhoomi says "I have the crops" she means *the verified Kaggle dataset*. When we say "the app's crops" we mean *YuNet crops of a video the user uploads*. They are two different things.

## 5. What exists right now

- **`video_head_v1`**: logistic regression on frozen CLIP ViT-L/14 features, trained on FF++ only (78,240 crops, with a compression-damaged copy of each train crop).
- Chosen on validation data only: top-20% aggregation, C=10, calibration.
- **Results (video AUC, higher is better, 0.5 = coin flip):**

| Test set | Phase 1 image model | video_head_v1 |
|---|---|---|
| FF++ test (same generators as training) | 0.75 | **0.93** |
| Celeb-DF (never seen), on the dataset's own MTCNN crops | 0.61 | **0.79** |
| Celeb-DF, 40 videos through **the app** (YuNet crops) | 0.51 | **0.57** |

Also in the repo: the app with a model picker, a note for "few frames only" verdicts, results files, `rahuloverview.md`, and Bhoomi's merged work. Everything is on branch `rahul-video` (and on the team repo). `main` is untouched.

## 6. The one real problem

The model **learned** from very tight MTCNN crops. The app **feeds it** wider YuNet crops (about 1.6 times the face box). I compared real dataset crops next to YuNet crops: the framing is clearly different. That most likely explains 0.79 in the lab versus 0.57 in the app. It is a likely cause, not yet proven.

**Fix plan:**
1. Make the app crop as tight as the training crops. Choose the setting by looking at the training crops, **never by trying values on Celeb-DF** (that would leak the test set).
2. Re-score the same videos and see if the AUC returns to about 0.75 to 0.79.
3. If it does not, train a second model on YuNet crops (needs full FF++ videos on Kaggle). Bhoomi can prepare those crops with Rahul's `extract_faces`.

## 7. Mistakes and surprises so far (so we do not repeat them)

1. **Kaggle draft sessions delete their files.** The first run's feature files vanished when the session restarted. We now train inside the same run and print the small results as text.
2. **Crop framing mismatch** (section 6). The extractor choice (MTCNN or YuNet) was in the plan as "decide early" and stayed open too long.
3. **A retyped model file was 54 bytes wrong.** The size check caught it. Lesson: copy results from the Kaggle log yourself, never retype.
4. **The app listed model v1 but could not load it** (it built its model list only once at start). Found in the live Chrome test, fixed.
5. **A fake dummy feature file** was sitting in the real features folder. Moved to a `_dummy` folder before training.
6. **Bhoomi's branch was on the team repo, not on Rahul's fork.** Rahul's commits were only on his fork. Both branches are now on the team repo.
7. **Tracker lines are out of date** on both sides (Bhoomi's "Train" line; weeks 12 and 13 rows). Update them.
8. **The Celeb-DF crop set has 890 real and only 300 fake videos**, so we report AUC, not plain accuracy.

## 8. What is left (in order)

| # | Task | Owner |
|---|---|---|
| 1 | Tighten the app crop and re-score the Celeb-DF videos | Rahul (with Claude) |
| 2 | Check the verdict bands (Trust Score cut-offs) on validation data, then on Celeb-DF | Rahul |
| 3 | Collect 20+ real face clips and 20+ AI-generated clips (Gemini, Veo, Sora and others) | Both |
| 4 | Test clips: phone video, many faces, long clip, no face. Log failures in `docs/Video_Test_Failures.md` | Bhoomi |
| 5 | Train v2 with AI-generated clips added (one more Kaggle run) | Rahul |
| 6 | **Freeze the model on 6 Jan** | Rahul |
| 7 | Fill the Phase 2 results table in `PROJECT_ROADMAP.md`; write `docs/Phase2_Summary.md` | Rahul / Bhoomi |
| 8 | Rehearse the demo twice (one real, one fake, one failure case) | Both |
| 9 | Final merge into `main` with a **normal merge commit, not squash**. Check commit emails match GitHub accounts | Rahul |

## 9. Rules that stay

- Push only to your own branch (`rahul-video` or `bhoomi-video`), never to `main`.
- Split data by **video source**, never by frame. Celeb-DF is **test only**.
- Choose settings on validation data only.
- Many small commits, each with a clear message.
