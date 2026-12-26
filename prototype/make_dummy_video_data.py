"""Make DUMMY video data so the whole video pipeline can be tried without real datasets.

    python prototype/make_dummy_video_data.py

Creates (everything is gitignored; nothing here is real data or a real result):
  prototype/test_videos/demo/*.mp4        short clips built from the face images in test_images
                                          (slow zoom, so they behave like video); one clip has no face
  data/dummy_video/splits.csv             fake dataset table: ffpp (train/val/test) + celebdf (test) + aivideo (train/val/test),
                                          columns video_id, source_id, dataset, label, split, crop_dir
  data/features/video/feats_000.npz       fake CLIP features for those crops (random, with a weak
                                          real/fake signal) -> lets train_video.py and eval_video.py run
Then rehearse the versioning (the numbers mean nothing; delete weights/video_head_v*.* and results/video_*.json after):
  python prototype/train_video.py --train-datasets ffpp --holdout aivideo --description "face-swap only"
  python prototype/train_video.py --train-datasets ffpp,aivideo --parent video_head_v1 --description "+ AI-generated video"
  python prototype/eval_video.py
"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from video_frames import _YuNet  # noqa: E402

W, H, FPS = 640, 480, 25


def face_images(min_face=140, n=8):
    det, out = _YuNet(), []
    for p in sorted(glob.glob(str(HERE / "test_images" / "*" / "*.*"))):
        im = cv2.imread(p)
        if im is None:
            continue
        r = det.largest(im)
        if r and r[0][2] >= min_face:
            out.append(im)
        if len(out) >= n:
            break
    return out


def letterbox(im):
    h, w = im.shape[:2]
    s = min(W / w, H / h)
    small = cv2.resize(im, (int(w * s), int(h * s)))
    canvas = np.full((H, W, 3), 20, np.uint8)
    y, x = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def write_clip(path, images, seconds_each=4, noise=0):
    rng = np.random.default_rng(0)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for im in images:
        base = letterbox(im)
        n = seconds_each * FPS
        for i in range(n):
            z = 1.0 + 0.08 * i / n                                  # slow zoom
            M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, z)
            f = cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
            if noise:
                f = np.clip(f + rng.normal(0, noise, f.shape), 0, 255).astype(np.uint8)
            vw.write(f)
    vw.release()


def make_clips():
    out = HERE / "test_videos" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    imgs = face_images()
    if len(imgs) < 4:
        sys.exit("need at least 4 face images in prototype/test_images")
    write_clip(out / "demo_clip_a.mp4", imgs[:3])
    write_clip(out / "demo_clip_b.mp4", imgs[3:6], noise=3)
    gradient = np.tile(np.linspace(40, 220, W, dtype=np.uint8), (H, 1))
    write_clip(out / "demo_no_face.mp4", [cv2.merge([gradient, gradient[::-1], gradient])], seconds_each=8)
    print("clips:", *sorted(p.name for p in out.glob("*.mp4")))


def make_features():
    rng = np.random.default_rng(0)
    D = 768
    direction = rng.normal(size=D); direction /= np.linalg.norm(direction)
    other = rng.normal(size=D); other -= other @ direction * direction; other /= np.linalg.norm(other)
    ai_direction = 0.5 * direction + 0.866 * other      # AI-generated video: related but different signal
    rows, X, splits = [], [], []

    def add(ds, split, n_src, strength, dirn=None):
        for s in range(n_src):
            src = f"{ds}_{split}_src{s}"
            for lab, vid in ((0, f"{src}_real"), (1, f"{src}_fake")):
                splits.append(dict(video_id=vid, source_id=src, dataset=ds, label=lab, split=split,
                                   crop_dir=f"crops/{ds}/{vid}"))
                for t in range(12):
                    for var in (("clean", "aug") if split == "train" else ("clean",)):
                        sig = lab * strength * (1.0 if rng.random() < 0.7 else 0.0) * 4
                        X.append(rng.normal(size=D) + sig * (direction if dirn is None else dirn))
                        rows.append(dict(video_id=vid, source_id=src, dataset=ds, label=lab, split=split,
                                         variant=var, time=t * 0.5))

    for sp, n in (("train", 30), ("val", 10), ("test", 10)):
        add("ffpp", sp, n, 1.0)
    add("celebdf", "test", 15, 0.6)
    for sp, n in (("train", 20), ("val", 8), ("test", 8)):
        add("aivideo", sp, n, 1.0, ai_direction)         # stand-in for Sora/Veo/Gemini videos (whole-frame crops)
    d = ROOT / "data" / "dummy_video"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(splits).to_csv(d / "splits.csv", index=False)
    f = ROOT / "data" / "features" / "video"; f.mkdir(parents=True, exist_ok=True)
    np.savez(f / "feats_000.npz", feats=np.array(X, np.float16), **{c: np.array([r[c] for r in rows]) for c in rows[0]})
    print(f"dummy dataset: {len(splits)} videos, {len(X)} crops -> {d / 'splits.csv'} and {f / 'feats_000.npz'}")


if __name__ == "__main__":
    make_clips()
    make_features()
