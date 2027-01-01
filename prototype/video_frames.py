"""Video -> face crops (Phase 2, step 1).

Reads a video, samples frames at a fixed rate, finds the largest face in each
sampled frame and returns / saves the face crop.

Usage:
    python prototype/video_frames.py clip.mp4                 # saves crops next to ./crops/<clip name>/
    python prototype/video_frames.py clip.mp4 --out my_dir --fps 2 --max-frames 30

From code:
    from video_frames import extract_faces
    faces = extract_faces("clip.mp4")      # list[FaceCrop]

Detector: OpenCV YuNet (small ONNX file, CPU, works everywhere) by default.
If `facenet_pytorch` is installed (Colab) you can ask for MTCNN with detector="mtcnn".
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

YUNET_PATH = Path(__file__).parent / "weights" / "face_detection_yunet_2023mar.onnx"
CROP_SIZE = 224          # CLIP input size
HI_SIZE = 448            # larger copy of each crop, used only for heatmaps
MARGIN = 0.05            # extra context around the face box (fraction of box size). The training crops (Kaggle
                         # dfds-mtcnn, MTCNN) are tight: YuNet finds the face box covering 86-92% of their width,
                         # i.e. margin 0.04-0.08. The app must frame faces the same way (it was 0.30 = 1.6x too wide).
MIN_FACE = 48            # ignore faces smaller than this many pixels (width)
DET_MAX_SIDE = 640       # frames are shrunk to this before detection (speed)


@dataclass
class FaceCrop:
    time: float          # second in the video
    frame_index: int
    image: Image.Image   # RGB, CROP_SIZE x CROP_SIZE (this is what gets scored)
    box: tuple[int, int, int, int]   # x, y, w, h in the original frame
    score: float         # detector confidence
    image_hi: Image.Image | None = None   # RGB, HI_SIZE x HI_SIZE (for heatmaps)


class _YuNet:
    def __init__(self):
        if not YUNET_PATH.exists():
            raise FileNotFoundError(
                f"{YUNET_PATH} missing. Download it from "
                "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
                "face_detection_yunet_2023mar.onnx")
        self.det = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), 0.7, 0.3, 5000)

    def largest(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        scale = min(1.0, DET_MAX_SIDE / max(h, w))
        small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1 else bgr
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.det.detect(small)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3])          # biggest box
        x, y, bw, bh = (f[:4] / scale).tolist()
        return (x, y, bw, bh), float(f[-1])


class _MTCNN:
    def __init__(self):
        from facenet_pytorch import MTCNN   # only needed if this detector is chosen
        self.m = MTCNN(keep_all=True, device="cpu")

    def largest(self, bgr: np.ndarray):
        boxes, probs = self.m.detect(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if boxes is None or len(boxes) == 0:
            return None
        i = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
        x1, y1, x2, y2 = boxes[i]
        return (x1, y1, x2 - x1, y2 - y1), float(probs[i])


def _make_detector(name: str):
    if name == "mtcnn":
        return _MTCNN()
    return _YuNet()


def _crop(bgr: np.ndarray, box, margin: float = MARGIN, size: int = CROP_SIZE) -> Image.Image:
    """Square crop centred on the face with some context, resized to size x size."""
    H, W = bgr.shape[:2]
    x, y, w, h = box
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = int(round(cx + side / 2)), int(round(cy + side / 2))
    # pad with edge pixels if the box leaves the frame
    pad = max(0, -x1, -y1, x2 - W, y2 - H)
    if pad:
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x1 += pad; x2 += pad; y1 += pad; y2 += pad
    patch = bgr[y1:y2, x1:x2]
    patch = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))


def _sample_indices(info: dict, fps: float, max_frames: int) -> tuple[list[int], float]:
    native = info["fps"] or 25.0
    total = info["frames"]
    if total <= 0:
        raise ValueError("Video has no readable frames")
    step = max(1, int(round(native / fps)))
    idxs = list(range(0, total, step))
    if len(idxs) > max_frames:                       # long video: spread the cap over its length
        idxs = [idxs[int(i)] for i in np.linspace(0, len(idxs) - 1, max_frames)]
    return idxs, native


def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("This file could not be read as a video (it may be empty, damaged or in an unsupported format).")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 0.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration"] = info["frames"] / info["fps"] if info["fps"] else 0.0
    cap.release()
    return info


def extract_faces(path: str, fps: float = 2.0, max_frames: int = 30,
                  detector: str = "yunet", progress=None) -> list[FaceCrop]:
    """Sample `fps` frames per second (at most `max_frames`, spread over the whole
    video) and return the largest-face crop of each frame that has a face.
    `progress(done, total)` is called after each sampled frame if given."""
    idxs, native = _sample_indices(video_info(path), fps, max_frames)

    det = _make_detector(detector)
    cap = cv2.VideoCapture(str(path))
    out: list[FaceCrop] = []
    for n, idx in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            res = det.largest(frame)
            if res is not None and res[0][2] >= MIN_FACE:
                box, score = res
                out.append(FaceCrop(time=idx / native, frame_index=idx,
                                    image=_crop(frame, box),
                                    image_hi=_crop(frame, box, size=HI_SIZE),
                                    box=tuple(int(v) for v in box), score=score))
        if progress:
            progress(n + 1, len(idxs))
    cap.release()
    return out


def extract_frames(path: str, fps: float = 2.0, max_frames: int = 30) -> list[FaceCrop]:
    """Whole-frame fallback for videos with no face (e.g. fully AI-generated scenes).
    Each frame is centre-cropped to a square and resized; `box` is the whole frame."""
    idxs, native = _sample_indices(video_info(path), fps, max_frames)
    cap = cv2.VideoCapture(str(path))
    out: list[FaceCrop] = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        side = min(h, w)
        x, y = (w - side) // 2, (h - side) // 2
        sq = frame[y:y + side, x:x + side]
        rgb = lambda n: Image.fromarray(cv2.cvtColor(cv2.resize(sq, (n, n), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        out.append(FaceCrop(time=idx / native, frame_index=idx, image=rgb(CROP_SIZE),
                            image_hi=rgb(HI_SIZE), box=(0, 0, w, h), score=0.0))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser(description="Video -> folder of face crops")
    ap.add_argument("video")
    ap.add_argument("--out", help="output folder (default: crops/<video name>)")
    ap.add_argument("--fps", type=float, default=2.0, help="frames sampled per second")
    ap.add_argument("--max-frames", type=int, default=30)
    ap.add_argument("--detector", choices=["yunet", "mtcnn"], default="yunet")
    ap.add_argument("--whole-frame", action="store_true",
                    help="skip face detection; centre-square whole frames (for fully AI-generated video: Sora/Veo/Gemini)")
    a = ap.parse_args()

    out = Path(a.out) if a.out else Path("crops") / Path(a.video).stem
    out.mkdir(parents=True, exist_ok=True)
    info = video_info(a.video)
    print(f"{a.video}: {info['width']}x{info['height']}, {info['fps']:.1f} fps, "
          f"{info['duration']:.1f}s, {info['frames']} frames")
    faces = (extract_frames(a.video, a.fps, a.max_frames) if a.whole_frame
             else extract_faces(a.video, a.fps, a.max_frames, a.detector))
    for f in faces:
        f.image.save(out / f"t{f.time:07.2f}_f{f.frame_index:06d}.jpg", quality=95)
    print(f"{len(faces)} face crops saved to {out}")
    if not faces:
        print("No face found - check the video or lower MIN_FACE.")


if __name__ == "__main__":
    main()
