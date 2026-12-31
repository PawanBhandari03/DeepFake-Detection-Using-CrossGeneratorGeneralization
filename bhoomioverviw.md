# 🌸 Bhoomi's Project Overview 🌸

> *A living diary of everything I do on this project. Every task, every plan, every small win gets written down here.* ✨

| | |
|---|---|
| 👩‍💻 **Who** | Bhoomi Kushwah |
| 🧸 **Team** | The Perceptrons: Pawan Bhandari (🖼️ images), Rahul Bramhankar & Bhoomi Kushwah (🎬 video) |
| 🎓 **Project** | Unified Content Authenticity Verification System (DeepFake Detection Using Cross-Generator Generalization) |
| 🏫 **College** | JSPM's BSIOTR, Wagholi, Pune · Guide: Dr. G. M. Bhandari (HOD) |
| 🌿 **My branch** | `bhoomi-video` (I never touch `main`) |
| 📌 **My focus** | Phase 2, the **Video** part 🎬 |

---

## 🗺️ The Big Picture

| Phase | What | Who | Status |
|---|---|---|---|
| 🖼️ **Phase 1** | Image deepfake detection | Pavan | ✅ Working prototype |
| 🎬 **Phase 2** | Video deepfake detection | Rahul + Bhoomi | 🌱 Just started |
| 📄 **Phase 3** | Document tamper localization | Team | ⏳ Later |

**Video goal:** upload a video → analyse the faces frame by frame → one **Trust Score** for the whole video + a **timeline** showing which moments look fake.
**Test setup:** train on **FaceForensics++**, test on **Celeb-DF v2** (unseen = the real test). Split by *video*, never by frame!

---

## 📊 Progress at a Glance

```
Phase 2 · Video   [███████████████░░░░░]  75%   (12 / 16 tasks done)
```

| Week | Dates | Topic | Status |
|---|---|---|---|
| 12 | Dec 14 – 20 | Video basics (frames + face crops) | ✅ Done (Rahul's `video_frames.py`) |
| 13 | Dec 21 – 27 | Prepare video data (FF++ and Celeb-DF) | 🚧 In progress (splits + data cards done; own crop run on FF++ not done) |
| 14 | Dec 28 – Jan 3 | Frame-level model | 🚧 In progress (Rahul trained `video_head_v1` on Dec 30; app-pipeline check and crop fix still open) |
| 15 | Jan 4 – 10 | From frames to one video score | 🔲 To do |
| 16 | Jan 11 – 17 | Phase 2 demo ⭐ | 🔲 To do |

Legend: ✅ done · 🚧 in progress · 🔲 to do · ⏸️ blocked


---

## ✅ Task Tracker (Phase 2 · Video)

### Week 12 · Video basics 🎞️
- [x] Read a video with OpenCV and sample frames (1–2 per second)
- [x] Detect and crop faces (Rahul's `video_frames.py`, YuNet)
- [x] Script: `video → folder of face crops`

### Week 13 · Prepare video data 📦
- [x] Run the script on a FaceForensics++ subset (c23 version — ran `video_frames.py`/`video_data.py` myself on 4 real raw FF++ c23 clips, 20 crops each, verified by eye)
- [x] Split by video ID into train / validation / test, and write a data card
- [x] Do the same for a Celeb-DF v2 test subset

### Week 14 · Frame-level model 🧠
- [x] Test the Phase 1 image model directly on face frames
- [x] Train CLIP + classifier on FF++ face crops (done by Rahul: `video_head_v1`, FF++ test AUC 0.93, Celeb-DF unseen 0.79)
- [x] Compare both, then make a results table (Rahul's table: Phase 1 model 0.75 / 0.61 vs `video_head_v1` 0.93 / 0.79; provisional until the Jan 6 freeze)

### Week 15 · One score per video 🎯
- [ ] Combine frame scores: average, maximum, top-20% average
- [ ] Test on Celeb-DF v2 (unseen) and compare the methods

### Week 16 · Phase 2 demo ⭐
- [ ] Heatmaps on the most suspicious frames
- [x] Timeline chart of the fake-score over the video
- [ ] Calibrate the video score and reuse the Trust Score bands
- [x] Add a Video tab to the Streamlit app
- [x] Write the Phase 2 summary (provisional — `docs/Phase2_Summary.md`, real numbers, marked provisional pending Rahul's Jan 6 freeze)

---

## 📓 My Work Log

*Newest first. One entry for each piece of work, however small.* 🐣

| Date | What I did | Branch / commit |
|---|---|---|
| 2026-12-28 | 📮 Found the official request pages for FaceForensics++ and Celeb-DF v2 and drafted the purpose text. **Forms not yet submitted** (Bhoomi to do) | `bhoomi` |
| 2026-12-29 | 📦 Hand-off to Rahul: checked all 3,990 `crop_dir` rows against Kaggle (0 missing, all 20 frames, labels match), viewed 20 random crops (all faces), wrote `docs/Handoff_to_Rahul.md`. Branch renamed to `bhoomi-video`. Official Celeb-DF zip still downloading | `bhoomi-video` |
| 2026-12-29 | ✅ Verified Kaggle datasets through the public API (all 3 exist; `dfds-mtcnn` DOES contain Celeb-DF, 1,190 videos; full Celeb-DF v2 copy found: `reubensuju/celeb-df-v2`). Built `splits.csv` (ffpp 70/15/15 by source group, celebdf test-only), added `ready` mode to `video_data.py`, wrote data cards and `docs/Dataset_Selection.md`. Non-face crops 0.8–4.2% (sampled). Not yet done: training, own YuNet crops | `bhoomi` |
| 2026-12-29 | 🔎 Searched for Kaggle video-deepfake datasets; Pawan's 3 slugs exist but could not be opened from here. Wrote `kaggle/inspect_video_datasets.py` to check size, columns, labels and Celeb-DF frames in a Kaggle notebook. Nothing inspected yet | `bhoomi` |
| 2026-12-30 | 🧪 Edge-case test of the frame extractor (empty, corrupt, 90 s, static-noise and synthetic clips); logged in `docs/Video_Test_Failures.md`. Finding: empty/corrupt files raise an uncaught `ValueError`, so the Video tab needs a friendly message. Real phone, group and AI clips still to test | `bhoomi-video` |
| 2026-12-31 | 🔄 Synced with Rahul: he trained `video_head_v1` (FF++ test 0.93, Celeb-DF unseen 0.79 on dataset crops, 0.66 through the app after his crop-margin fix). Updated this tracker (train and compare ticked as his work, branch name, week 14). Next for me: demo clips, Video tab tests, summary | `bhoomi-video` |
| 2026-12-31 | 🧪 Tested Rahul's `video_head_v1` (from his fork, in a separate copy so my branch stays clean) on 6 Celeb-DF test clips: 3 of 4 fakes flagged, 1 fake and both real clips went to Needs Human Review. Logged in `docs/Video_Test_Failures.md`. Still to test: phone, long, many-face and AI clips | `bhoomi-video` |
| 2027-01-02 | 🧪 Full test of `video_head_v1` on 10 own clips (5 real, 5 AI-generated) for Review-I: 0/5 real correctly "Authentic" (3 wrongly flagged as manipulated — long, many-face, no-face clips), 0/5 AI clips correctly flagged (known limitation). Logged as a serious open issue for Rahul before the freeze | `bhoomi-video` |
| 2027-01-02 | 📄 Ran my own extraction script on 4 raw FF++ c23 clips (2 real, 2 Deepfakes-swapped), verified the crops by eye. Wrote the provisional `Phase2_Summary.md` with real AUC numbers and both honest limits, and `Video_Demo_Rehearsal.md` as a checklist for the 10 Jan demo. Still blocked on Rahul: calibration, freeze, final numbers | `bhoomi-video` |
| 2026-12-28 | 🧪 Set up the Python environment, ran the real baseline (Phase 1 model on face crops) on demo clips, and checked the Video tab with a headless test: no errors, timeline and gallery render. A clip with no face falls back to whole frames. | `bhoomi` |
| 2026-12-28 | 📝 Added draft `docs/Phase2_Summary.md` and `docs/Video_Test_Failures.md` | `bhoomi` |
| 2026-12-28 | 🗂️ Wrote `prototype/video_data.py` (splits by `source_id`, crop extraction) and data cards in `docs/data_cards/` | `bhoomi` |
| 2026-12-28 | 🤝 Pulled Rahul's `rahul-video` work (frame extraction, detector, training and eval scripts, Video tab, plans) and merged it into `bhoomi` | `bhoomi` |
| 2026-12-28 | 🌱 Cloned and pulled the project, created my own `bhoomi` branch, and started this overview | `bhoomi` |

<!-- Add new rows at the top of the table, newest first. -->

---

## 🧪 Results Board (Video)

*Filled in as experiments finish.*

| Experiment | Trained on | Tested on | Frame AUC | Video AUC | Notes |
|---|---|---|---|---|---|
| _(none yet)_ | | | | | |

---

## 💡 Decisions and Learnings

- 🌿 All of my work goes to branch `bhoomi`. `main` stays untouched.
- 🎞️ Splits are made **by video ID**, never by frame, to avoid data leakage.
- _(add more as we go)_

---

## 🚧 Blockers and Questions

- _(none yet)_

---

## 🔗 Handy Links

- 📘 [Project README](README.md)
- 🗺️ [Full Project Roadmap](PROJECT_ROADMAP.md)
- 📚 [Docs](docs/)

---

<p align="center">Made with 💖 and lots of ☕ by Bhoomi</p>
