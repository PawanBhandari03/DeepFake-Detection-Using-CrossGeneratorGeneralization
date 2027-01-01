"""Video phase: CLIP features for face crops, on a Kaggle (or Colab) GPU.

Input  : a dataset folder that contains
           splits.csv   columns: video_id, source_id, dataset, label (0 real / 1 fake), split (train/val/test), crop_dir
           <crop_dir>/  the 224x224 face crops of that video (made by prototype/video_frames.py)
         Put it in Kaggle as a dataset (zip the folder), or on Drive for Colab. Set INPUT below if auto-detect fails.
Output : /kaggle/working/feats/feats_000.npz, feats_001.npz ...   (download them into data/features/video/)
         each file: feats (N x 768, float16), video_id, source_id, dataset, label, split, variant, time

Same recipe as the image extraction: frozen CLIP ViT-L/14 image encoder, half precision, crops re-saved as
JPEG q95 first (the app does the same). Rows of split == "train" also get a degraded variant (resize + JPEG q50-85)
so the head learns to survive video compression - the "compression augmentation".
Nothing is trained here.
"""
import copy, glob, io, os, random, re, subprocess, sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "huggingface_hub"], check=False)

import numpy as np
import pandas as pd
import torch
from PIL import Image

INPUT = os.environ.get("VIDEO_INPUT", "")          # folder with splits.csv; empty = auto-detect
OUT = os.environ.get("VIDEO_OUT", "/kaggle/working/feats" if os.path.exists("/kaggle") else "feats")
CHUNK = 4000                                        # crops per output file
SEED = 0
VIDEO_CROPS = os.environ.get("VIDEO_CROPS", "")      # root of ready-made crops, if not under /kaggle/input
os.makedirs(OUT, exist_ok=True)
random.seed(SEED); np.random.seed(SEED)

SPLITS_URL = ("https://raw.githubusercontent.com/RAHUL0408-B/DeepFake-Detection-Using-CrossGeneratorGeneralization/"
              "rahul-video/docs/data_cards/splits.csv")
if not INPUT:
    hits = glob.glob("/kaggle/input/**/splits.csv", recursive=True) + glob.glob("/content/**/splits.csv", recursive=True)
    if not hits:
        print("splits.csv not found in the inputs. Folders under /kaggle/input:",
              [os.path.join(r, d) for r, ds, _ in os.walk("/kaggle/input") for d in ds if r.count("/") <= 4][:20])
        print("Downloading splits.csv from GitHub instead ...")
        os.makedirs("/kaggle/working/splits", exist_ok=True) if os.path.exists("/kaggle") else os.makedirs("splits", exist_ok=True)
        dst = "/kaggle/working/splits" if os.path.exists("/kaggle") else "splits"
        import urllib.request
        urllib.request.urlretrieve(SPLITS_URL, os.path.join(dst, "splits.csv"))
        hits = [os.path.join(dst, "splits.csv")]
    INPUT = os.path.dirname(hits[0])
print("input:", INPUT)
splits = pd.read_csv(os.path.join(INPUT, "splits.csv"))
print(splits.groupby(["dataset", "split", "label"]).video_id.nunique())

# ------------------------------------------------------------------ CLIP (frozen, image part only)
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
    """Video-compression-like damage: shrink, then JPEG, then back to 224."""
    s = random.choice([112, 144, 176])
    img = img.resize((s, s), Image.BICUBIC).resize((224, 224), Image.BICUBIC)
    return jpeg_rt(img, random.randint(50, 85))


# ------------------------------------------------------------------ main loop
buf, meta, n_files = [], [], 0


def flush():
    global buf, meta, n_files
    if not buf:
        return
    m = pd.DataFrame(meta)
    np.savez(os.path.join(OUT, f"feats_{n_files:03d}.npz"), feats=encode(np.stack(buf)),
             **{c: m[c].to_numpy() for c in m.columns})
    print(f"saved chunk {n_files}: {len(buf)} crops", flush=True)
    buf, meta, n_files = [], [], n_files + 1


_ROOTS = {}


def _crop_roots(crop_dir):
    """Folders that contain the first part of crop_dir. Kaggle may mount a dataset at /kaggle/input/<name> or one
    level deeper (/kaggle/input/datasets/<owner>/<name>), so search for it once and remember the answer."""
    top = crop_dir.replace("\\", "/").split("/")[0]
    if top not in _ROOTS:
        hits = glob.glob(f"/kaggle/input/**/{top}", recursive=True)
        _ROOTS[top] = [os.path.dirname(h) for h in hits if os.path.isdir(h)] + ([VIDEO_CROPS] if VIDEO_CROPS else [])
        print("crop roots for", top, "->", _ROOTS[top])
    return _ROOTS[top]


def find_crops(crop_dir):
    """crop_dir is relative. video_data.py saves crops under the repo root (crops/...) while splits.csv sits in
    data/video/, so look next to splits.csv first, then in the parent folders (also fine after zipping both together)."""
    here = os.path.abspath(INPUT)
    for _ in range(4):
        files = sorted(glob.glob(os.path.join(here, crop_dir, "*.jpg")))
        if files:
            return files
        here = os.path.dirname(here)
    # ready-made crops (Kaggle dfds-mtcnn): crop_dir is relative to /kaggle/input/<dataset>/
    for root in _crop_roots(crop_dir):
        files = sorted(glob.glob(os.path.join(root, crop_dir, "*.jpg")))
        if files:
            return files
    return []


for r in splits.itertuples():
    files = find_crops(r.crop_dir)
    for fp in files:
        t = re.search(r"t(\d+\.\d+)", os.path.basename(fp))
        t = float(t.group(1)) if t else -1.0
        img = Image.open(fp).convert("RGB").resize((224, 224))
        variants = [("clean", jpeg_rt(img, 95))]
        if r.split == "train":
            variants.append(("aug", jpeg_rt(degrade(img), 95)))
        for name, im in variants:
            buf.append(np.asarray(im))
            meta.append(dict(video_id=r.video_id, source_id=r.source_id, dataset=r.dataset, label=int(r.label),
                             split=r.split, variant=name, time=t))
        if len(buf) >= CHUNK:
            flush()
flush()
if n_files == 0:
    sys.exit("No crops were found, nothing saved. Check the 'crop roots' line above and that dfds-mtcnn is an input.")
print("done:", n_files, "files in", OUT)

# ------------------------------------------------------------------ stage 2: train + evaluate right here
# Features are big (~180 MB) and a draft session loses them, so train on the spot and print the small results
# as text (copy them from the log). Set VIDEO_TRAIN=0 to skip.
if os.environ.get("VIDEO_TRAIN", "1") == "1":
    import base64, json, shutil
    REPO = "/kaggle/working/repo" if os.path.exists("/kaggle") else "repo"
    BRANCH = os.environ.get("VIDEO_BRANCH", "rahul-video")
    if not os.path.exists(REPO):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", BRANCH,
                        "https://github.com/RAHUL0408-B/DeepFake-Detection-Using-CrossGeneratorGeneralization.git", REPO],
                       check=True)
    py = [sys.executable, os.path.join(REPO, "prototype", "train_video.py"), "--features", OUT,
          "--train-datasets", "ffpp", "--holdout", "celebdf",
          "--description", "FF++ c23 (MTCNN crops), CLIP ViT-L/14 features; Celeb-DF unseen"]
    subprocess.run(py, check=True)
    subprocess.run([sys.executable, os.path.join(REPO, "prototype", "eval_video.py"), "--features", OUT], check=True)
    small = "/kaggle/working/small_results" if os.path.exists("/kaggle") else "small_results"
    os.makedirs(small, exist_ok=True)
    for sub, pats in (("weights", ("video_head_v*",)), ("results", ("video_train_v*", "video_results.json"))):
        for pat in pats:
            for f in glob.glob(os.path.join(REPO, "prototype", sub, pat)):
                shutil.copy(f, small)
    print("\n=== RESULTS (copy everything between the markers) ===")
    for f in sorted(glob.glob(os.path.join(small, "*"))):
        raw = open(f, "rb").read()
        print(f"##### FILE {os.path.basename(f)} ({len(raw)} bytes) base64 #####")
        print(base64.b64encode(raw).decode())
    print("##### END #####")
    shutil.make_archive(small, "zip", small)

