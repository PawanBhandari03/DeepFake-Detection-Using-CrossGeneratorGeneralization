# Rahul's Project Overview (Phase 2, Video)

> A running log of everything I do on the video phase. Newest entries first in the work log.

| | |
|---|---|
| **Who** | Rahul Bramhankar |
| **Team** | The Perceptrons: Pawan Bhandari (images), Rahul Bramhankar and Bhoomi Kushwah (video) |
| **My branch** | `rahul-video` (I never push to `main`). Bhoomi's branch is `bhoomi`; her overview is [bhoomioverviw.md](bhoomioverviw.md) |
| **My focus** | Video model and pipeline: frame and face extraction, scoring, training, evaluation, calibration |
| **Deadline** | 10 Jan 2027 (plan: [docs/Video_Plan_Jan10.md](docs/Video_Plan_Jan10.md)) |

## Rules I follow
1. Push only to my own branch (`rahul-video`). Never to `main` (the live app redeploys from it).
2. Many small commits, each with one clear change.
3. Merge branches with a normal merge commit, not squash, so every commit keeps its author.
4. Split data by `source_id`, report seen (FF++) and unseen (Celeb-DF) results together, choose thresholds on validation only.

## What exists now (all on `rahul-video`)

| Piece | File | State |
|---|---|---|
| Video to face crops (YuNet, 2 fps, max 30 frames, whole-frame fallback, `--whole-frame`) | `prototype/video_frames.py` | Done, tested on demo and real clips |
| Score a video: one crop per frame, CLIP, head, aggregate, Trust Score, timeline, top frames | `prototype/video_detector.py` | Done, runs the real CLIP model |
| Demo mode (real sampling, random scores) so the tab works without a model | `video_detector.demo_result` | Done |
| Video tab with model picker, timeline, heatmaps, notes | `prototype/video_ui.py`, `video_app.py`, page added in `app.py` | Done, headless-tested |
| Versioned models `video_head_v1`, `v2`, ... never overwritten | `prototype/video_models.py`, `train_video.py` | Done, tested on dummy data |
| Train head, Platt calibration, aggregation and bands chosen on validation, leakage check | `prototype/train_video.py` | Done, tested on dummy data only |
| Seen vs unseen table for every model version | `prototype/eval_video.py` | Done, tested on dummy data only |
| GPU feature extraction (Kaggle or Colab), with compression augmentation | `kaggle/video_extract/` | Written, not yet run on real data |
| Dummy dataset to rehearse the pipeline | `prototype/make_dummy_video_data.py` | Done |
| Batch check of a folder of videos against labels | `prototype/check_videos.py` | Done, used on 4 real clips |
| Colab and Kaggle steps in order | `docs/Video_Colab_Runbook.md` | Done |
| Merge of Bhoomi's work (`video_data.py`, data cards, summary draft, failures log) | merge commit on `rahul-video` | Done, no conflicts |

## Results so far (Phase 1 image model, no video training)

First real-world check, 28 Dec 2026, 4 phone-quality clips, no faces in any (whole-frame mode):

| Video | True label | Trust Score | Outcome |
|---|---|---|---|
| Street with cars (WhatsApp) | real | 93 | correct |
| Road with a person walking (WhatsApp) | real | 90 | correct |
| Flowering tree close-up (WhatsApp) | real | 15 | **wrong** (4 blurry frames drove the score) |
| `gemini_generated_video_602a6fde` | AI-generated | 47 | **uncertain** ("Needs Human Review") |

Meaning: the image model alone cannot separate modern AI video from real video. This is the baseline a trained video model has to beat. Details: `prototype/results/video_check_results.json`. Four clips is a sanity check, not a benchmark.

## Work log (newest first)

| Date | What I did |
|---|---|
| 2026-12-31 | Found why the app scores lower than the lab number: training crops (MTCNN) are tight, app crops (YuNet, margin 0.30) were 1.6x wider. Set the margin to 0.05 (measured on the dataset crops). Re-scored 120 Celeb-DF test videos through the app: AUC 0.62 -> 0.66 (lab number on dataset crops: 0.79). Margin helps but is not the whole gap. Filled the Phase 2 table in `PROJECT_ROADMAP.md` (provisional). Ticked finished items in `docs/Video_Plan_Rahul.md` | 
| 2026-12-30 | Kaggle GPU run finished (118,920 feature rows). Trained `video_head_v1` on FF++ train and evaluated: video AUC 0.93 on FF++ test (seen), **0.79 on unseen Celeb-DF** against 0.61 for the Phase 1 image model on the same data. Chosen on val: top-20% aggregation, C=10. Numbers in `prototype/results/video_v1_kaggle_2026-12-30.json`. Still to do: copy `video_head_v1.npz` from the Kaggle log into the repo | 
| 2026-12-29 | Downloaded by hand by Rahul: Celeb-DF-v2 (9.5 GB, 590+300 real, 5,639 fake, official test list). Checked it is complete. Baseline: Phase 1 image model on 20 real + 20 fake from the official test list gives video AUC about 0.52 (chance); real 10/20 correct, fake 3/20 caught. File: `prototype/results/celebdf_baseline_2026-12-29.json` | 
| 2026-12-29 | Merged Bhoomi's 4 newer commits (dataset verification, `splits.csv`, FF++/Celeb-DF data cards, `Dataset_Selection.md`) with a normal merge commit. `video_extract.py` now reads her ready-made crops from `/kaggle/input/dfds-mtcnn`. Headless live test of the Video page: no errors. Chrome extension was not connected, so no browser test | 
| 2026-12-29 | Merged Bhoomi's `bhoomi` branch (from the team repo `PawanBhandari03/...`) into `rahul-video` with a normal merge commit. Made `video_extract.py` find the crops that `video_data.py` writes. Tested `video_data.py` end to end on 4 real clips. Wrote this overview |
| 2026-12-28 | Checked 4 real clips (3 real phone clips, 1 Gemini-generated); wrote `check_videos.py`; recorded results |
| 2026-12-26 | Versioned video models and the model picker; dummy data; Video tab and demo mode; `train_video.py`, `eval_video.py`, `video_extract`, `video_detector.py` |
| 2026-12-25 | `video_frames.py` (YuNet), tested on a clip built from face images; added `opencv-python-headless` |
| 2026-12-24 | Plan for 10 Jan with the Rahul and Bhoomi split; plan PDFs |

## Blockers and what I need

- **FaceForensics++ and Celeb-DF access forms are still not submitted** (Bhoomi has drafted the text).
- **A Celeb-DF-v2 zip is on Google Drive** (link given 29 Dec). Not downloaded yet: it is a large file from a link whose owner is not shown, so it must be downloaded by hand (and checked) first. Then run `python prototype/video_data.py celebdf --root <folder> --rule celebdf --test-only`. Celeb-DF is test only, never training.
- **No fake training set yet.** Without FF++ (or a Kaggle substitute) there is nothing to train video v1 on. Bhoomi is checking Kaggle datasets with `kaggle/inspect_video_datasets.py`.
- **No real face videos yet** (Rahul to provide); all clips so far have no faces.
- **Colab run to train v1 and v2** has not happened.

## Next steps
(Bhoomi's `docs/Dataset_Selection.md` already picked the data: FF++ c23 + Celeb-DF crops from Kaggle `omkarpphadtare/dfds-mtcnn`; her split file is `docs/data_cards/splits.csv`.)
7. (31 Dec) Kaggle job 2 written: `kaggle/video_extract_yunet/` trains `video_head_v2` on YuNet crops of the same 2,800 FF++ videos and splits as v1. Needs you to run it on Kaggle (Save & Run All), then restore the results and re-score Celeb-DF through the app.
1. On Kaggle: add input `omkarpphadtare/dfds-mtcnn`, plus a small dataset holding `docs/data_cards/splits.csv`; run `kaggle/video_extract/video_extract.py` (needs my Kaggle username in `kernel-metadata.json`).
2. Download the feature files into `data/features/video/`, then `train_video.py` on `ffpp train` (thresholds on `ffpp val`) and `eval_video.py` on `ffpp test` (seen) and `celebdf test` (unseen).
3. Train v2 with AI-generated clips added; compare v1, v2 and the Phase 1 baseline.
4. (done 30 Dec) Video tab warns when a flag rests on under 25% suspicious frames.
5. Caveat: those crops are MTCNN 20 frames, the app uses YuNet 2 fps; check the score shift at demo time.
5. Add a note in the app when a verdict rests on a few frames only.
6. Freeze the model on 6 Jan; demo on 10 Jan.
