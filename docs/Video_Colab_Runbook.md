# Video phase — Colab / Kaggle runbook (Rahul)

Everything heavy (CLIP) runs on a GPU. Scripts live in the repo; notebooks only call them.
Branch: `rahul-video`. Never push to `main`.

## 0. Set up a Colab session
```
!git clone -b rahul-video https://github.com/RAHUL0408-B/DeepFake-Detection-Using-CrossGeneratorGeneralization.git
%cd DeepFake-Detection-Using-CrossGeneratorGeneralization
!pip install -q -r prototype/requirements.txt
from google.colab import drive; drive.mount('/content/drive')
```
Datasets stay as `.zip` in Drive (`VideoPhase/`); unzip to `/content/` each session.

## 1. Videos -> face crops (CPU is fine)
```
!python prototype/video_frames.py /content/videos/xyz.mp4 --out /content/crops/ffpp/xyz
```
Bhoomi's `video_data.py` loops this over the datasets and writes `splits.csv`
(`video_id, source_id, dataset, label, split, crop_dir`). Split by `source_id`.

## 2. Baseline: Phase 1 model, no retraining (GPU)
```
!python prototype/video_detector.py /content/videos/xyz.mp4
```
Prints Trust Score, verdict, notes. One crop per frame, so about 30 CLIP runs per video.

## 3. Features for all crops (GPU)
Put `splits.csv` + the crop folders in one folder, then:
```
%env VIDEO_INPUT=/content/VideoPhase
!python kaggle/video_extract/video_extract.py
```
Output `feats/feats_000.npz ...` -> copy to `data/features/video/`. Train rows also get a compression-augmented copy.

## 4. Train, calibrate, evaluate (CPU is fine) — every run adds a NEW model version
Models are versioned like the image heads: `video_head_v1`, `v2`, ... Training never overwrites an old one, and
all versions show up in the Video tab's model picker.
```
# v1: face-swap videos only; AI-generated video deliberately held out (honest "unseen" test)
!python prototype/train_video.py --train-datasets ffpp --holdout aivideo --description "face-swap only"
# v2: same recipe + new data; v1 stays untouched
!python prototype/train_video.py --train-datasets ffpp,aivideo --parent video_head_v1 --description "+ AI-generated video"
!python prototype/eval_video.py      # every version x every dataset, marked [seen]/[unseen] -> results/video_results.json
```
Paste the printed table into `PROJECT_ROADMAP.md` section 9. Push the new `video_head_v<N>.*` files; never delete old ones.

**AI-generated video data (Sora / Veo / Gemini clips):** dataset name `aivideo` in `splits.csv`. There is often no
face to crop, so make its crops with `python prototype/video_frames.py clip.mp4 --whole-frame`.

## 5. Push (only the small files)
```
!git add prototype/weights/video_head.* prototype/results/video_*.json
!git commit -m "Add trained video head and results"
!git push origin rahul-video
```
Do not push videos, crops or feature files.

## Deadlines
Data by 28 Dec · head trained by 3 Jan · **model frozen 6 Jan** · deadline 10 Jan.
