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

## 4. Train, calibrate, evaluate (CPU is fine)
```
!python prototype/train_video.py            # writes weights/video_head.npz + .json, results/video_train.json
!python prototype/eval_video.py --seen ffpp --unseen celebdf    # table -> results/video_results.json
```
Paste the printed table into `PROJECT_ROADMAP.md` section 9.

## 5. Push (only the small files)
```
!git add prototype/weights/video_head.* prototype/results/video_*.json
!git commit -m "Add trained video head and results"
!git push origin rahul-video
```
Do not push videos, crops or feature files.

## Deadlines
Data by 28 Dec · head trained by 3 Jan · **model frozen 6 Jan** · deadline 10 Jan.
