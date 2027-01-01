"""Video phase, job 2: train the head on crops made by the SAME pipeline the app uses (YuNet), on a Kaggle GPU.

Why: video_head_v1 learned from the Kaggle dataset's tight MTCNN crops, but the app cuts faces with YuNet
(prototype/video_frames.py). Through the app v1 scores AUC ~0.66 on Celeb-DF against 0.79 on the dataset's own crops.
Training on app-style crops removes that mismatch.

Same videos, same splits as v1 (so the comparison is fair): the 2,800 FF++ c23 videos listed in splits.csv
(dataset == "ffpp"), mapped to the full video files through metadata_mtcnn.csv of dfds-mtcnn.

Kaggle inputs to attach:
  1. omkarpphadtare/dfds-mtcnn   (only metadata_mtcnn.csv is read, to map video_id -> original video file)
  2. xdxd003/ff-c23              (the full FF++ c23 videos, 17.9 GB, read in place, nothing is downloaded)
  3. rahulbramhankar04/video-splits   (splits.csv; downloaded from GitHub if missing)
Internet: ON (CLIP weights, git clone of the repo).

Per video: frames at 2 fps, at most 30, largest face by YuNet, margin 0.05, 224x224 - exactly extract_faces() of the app.
Then: frozen CLIP ViT-L/14 features (same recipe as video_extract.py, train rows also get a compression-degraded copy),
train_video.py, eval_video.py, and the small result files printed as base64 text (copy them from the log; a draft
session loses its files). Celeb-DF is NOT processed here: it is scored on the PC through the real app pipeline.
Set VIDEO_TRAIN=0 to stop after the features.
"""
import base64, glob, io, os, random, re, shutil, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "huggingface_hub"], check=False)

import numpy as np
import pandas as pd
import torch
from PIL import Image

KAGGLE = os.path.exists("/kaggle")
WORK = "/kaggle/working" if KAGGLE else "work"
OUT = os.path.join(WORK, "feats_yunet")
REPO = os.path.join(WORK, "repo")
BRANCH = os.environ.get("VIDEO_BRANCH", "rahul-video")
CHUNK, SEED = 4000, 0
os.makedirs(OUT, exist_ok=True)
random.seed(SEED); np.random.seed(SEED)

if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", BRANCH,
                    "https://github.com/RAHUL0408-B/DeepFake-Detection-Using-CrossGeneratorGeneralization.git", REPO],
                   check=True)
sys.path.insert(0, os.path.join(REPO, "prototype"))
import video_frames as vf                       # the app's own extractor (YuNet, margin from the repo)
print("crop margin used:", vf.MARGIN, "| detector: yunet | fps 2 | max 30 frames")

# ------------------------------------------------------------------ which videos: same as v1
splits_hits = glob.glob("/kaggle/input/**/splits.csv", recursive=True)
splits_path = splits_hits[0] if splits_hits else os.path.join(REPO, "docs", "data_cards", "splits.csv")
splits = pd.read_csv(splits_path)
splits = splits[splits.dataset == "ffpp"].reset_index(drop=True)
meta_hits = glob.glob("/kaggle/input/**/metadata_mtcnn.csv", recursive=True)
if not meta_hits:
    sys.exit("metadata_mtcnn.csv not found: attach omkarpphadtare/dfds-mtcnn as an input")
meta = pd.read_csv(meta_hits[0])[["video_id", "category", "original_file"]]
splits = splits.merge(meta, on="video_id", how="left")

FOLDER = {"Real": "original", "original": "original"}              # metadata category -> folder name in ff-c23
index = {}
for p in glob.glob("/kaggle/input/**/*.mp4", recursive=True):       # (folder, stem) -> path
    index[(Path(p).parent.name, Path(p).stem)] = p
print("videos found in the inputs:", len(index))


def find_video(row):
    stem = Path(str(row.original_file)).stem
    folder = FOLDER.get(row.category, row.category)
    return index.get((folder, stem))


splits["path"] = [find_video(r) for r in splits.itertuples()]
missing = splits.path.isna().sum()
print(f"matched {len(splits) - missing} of {len(splits)} FF++ videos; missing {missing}")
if missing > 0.1 * len(splits):
    print("examples of unmatched:", splits[splits.path.isna()][["video_id", "category", "original_file"]].head(5).to_dict("records"))
    sys.exit("too many videos not found - check the ff-c23 folder layout")
splits = splits.dropna(subset=["path"]).reset_index(drop=True)
print(splits.groupby(["split", "label"]).video_id.nunique())

# ------------------------------------------------------------------ face crops with the app's extractor (parallel)


def work(i):
    try:
        import cv2
        cv2.setNumThreads(1)
        crops = vf.extract_faces(splits.path[i], fps=2.0, max_frames=30, detector="yunet")
        if not crops:
            return i, None, None
        return i, np.stack([np.asarray(c.image.convert("RGB").resize((224, 224))) for c in crops]), [c.time for c in crops]
    except Exception as e:                                           # a broken video must not kill the run
        return i, None, str(e)[:80]


pool = Pool(max(2, (os.cpu_count() or 2)))      # created before CUDA is initialised below (fork after CUDA init can hang)

# ------------------------------------------------------------------ CLIP (frozen, image part only), same as video_extract.py
import open_clip
from huggingface_hub import hf_hub_download
from open_clip.model import _build_vision_tower
from safetensors import safe_open

dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = open_clip.get_model_config("ViT-L-14-quickgelu")
with torch.device("meta"):
    visual = _build_vision_tower(cfg["embed_dim"], cfg["vision_cfg"], quick_gelu=True)
path = hf_hub_download("timm/vit_large_patch14_clip_224.openai", "open_clip_model.safetensors")
with safe_open(path, framework="pt") as f:
    w = {k[len("visual."):]: f.get_tensor(k) for k in f.keys() if k.startswith("visual.")}
visual.load_state_dict(w, assign=True)
visual = visual.to(dev).eval()
if dev == "cuda":
    visual = visual.half()
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def encode(arr, bs=128):
    out = []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(arr[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        out.append(visual(x.half() if dev == "cuda" else x).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out) if out else np.zeros((0, 768), np.float16)


def jpeg_rt(img, q):
    b = io.BytesIO(); img.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def degrade(img):
    s = random.choice([112, 144, 176])
    img = img.resize((s, s), Image.BICUBIC).resize((224, 224), Image.BICUBIC)
    return jpeg_rt(img, random.randint(50, 85))


buf, rows, n_files = [], [], 0


def flush():
    global buf, rows, n_files
    if not buf:
        return
    m = pd.DataFrame(rows)
    np.savez(os.path.join(OUT, f"feats_{n_files:03d}.npz"), feats=encode(np.stack(buf)),
             **{c: m[c].to_numpy() for c in m.columns})
    print(f"saved chunk {n_files}: {len(buf)} crops", flush=True)
    buf, rows, n_files = [], [], n_files + 1


t0, no_face, done = time.time(), [], 0
if True:
    for i, crops, times in pool.imap(work, range(len(splits)), chunksize=2):
        done += 1
        r = splits.loc[i]
        if crops is None:
            no_face.append((r.video_id, times))
            continue
        for k in range(len(crops)):
            img = Image.fromarray(crops[k])
            variants = [("clean", jpeg_rt(img, 95))]
            if r.split == "train":
                variants.append(("aug", jpeg_rt(degrade(img), 95)))
            for name, im in variants:
                buf.append(np.asarray(im))
                rows.append(dict(video_id=r.video_id, source_id=r.source_id, dataset="ffpp", label=int(r.label),
                                 split=r.split, variant=name, time=float(times[k])))
            if len(buf) >= CHUNK:
                flush()
        if done % 100 == 0:
            print(f"  {done}/{len(splits)} videos, {time.time() - t0:.0f}s, no-face so far {len(no_face)}", flush=True)
flush()
pool.close()
print(f"videos with no face (skipped): {len(no_face)} of {len(splits)}; first: {no_face[:5]}")
if n_files == 0:
    sys.exit("No crops were produced; nothing saved.")
print("done:", n_files, "files in", OUT)

# ------------------------------------------------------------------ train + evaluate here, print the small results
if os.environ.get("VIDEO_TRAIN", "1") == "1":
    desc = "FF++ c23 (YuNet crops as in the app, margin %.2f), CLIP ViT-L/14; same videos and splits as v1" % vf.MARGIN
    subprocess.run([sys.executable, os.path.join(REPO, "prototype", "train_video.py"), "--features", OUT,
                    "--train-datasets", "ffpp", "--holdout", "celebdf", "--parent", "video_head_v1",
                    "--description", desc], check=True)
    subprocess.run([sys.executable, os.path.join(REPO, "prototype", "eval_video.py"), "--features", OUT], check=True)
    small = os.path.join(WORK, "small_results_yunet")
    os.makedirs(small, exist_ok=True)
    for sub, pats in (("weights", ("video_head_v*",)), ("results", ("video_train_v*", "video_results.json"))):
        for pat in pats:
            for f in glob.glob(os.path.join(REPO, "prototype", sub, pat)):
                if "video_head_v1" in f or f.endswith("video_train_v1.json"):
                    continue                                          # v1 is already in the repo
                shutil.copy(f, small)
    print("\n=== RESULTS (copy everything between the markers) ===")
    for f in sorted(glob.glob(os.path.join(small, "*"))):
        raw = open(f, "rb").read()
        print(f"##### FILE {os.path.basename(f)} ({len(raw)} bytes) base64 #####")
        print(base64.b64encode(raw).decode())
    print("##### END #####")
