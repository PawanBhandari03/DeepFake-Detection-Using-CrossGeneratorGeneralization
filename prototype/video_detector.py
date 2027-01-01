"""Video analysis (Phase 2): video -> one Trust Score + timeline + suspicious frames.

    from video_detector import analyze_video
    result = analyze_video("clip.mp4")          # VideoResult

Pipeline: sample frames -> largest face per frame (whole frame if no face is found)
-> ONE 224x224 crop per frame -> frozen CLIP encoder -> head -> calibrated probability
per frame -> aggregate -> video Trust Score.

Deliberately does NOT call Detector.analyze(): that cuts 10 patches per image, which would be
about 300 CLIP runs for a 30-frame video. One crop per frame = 30 runs.

Heavy imports (torch, CLIP) are loaded lazily, so `aggregate`, `fake_result` and the dataclass
can be imported on a machine without PyTorch (the Video tab is built against `fake_result`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from video_frames import extract_faces, extract_frames

AGG_MODES = ("mean", "max", "top20")
DEFAULT_AGG = "top20"          # replaced by the mode chosen on the validation split (eval_video.py)
SUSPICIOUS = 0.5               # frame probability above which a moment counts as suspicious
N_TOP = 3                      # suspicious frames shown with a heatmap


@dataclass
class VideoResult:
    video_score: int                       # 0-100 Trust Score (100 = authentic)
    p_fake: float                          # video-level probability of fake
    verdict: str                           # Likely Authentic / Needs Human Review / Likely ... Manipulated
    verdict_colour: str
    times: list[float]                     # second of each scored frame
    frame_p_fake: list[float]              # per-frame fake probability (same order as times)
    top_frames: list[tuple] = field(default_factory=list)   # (time, face_crop, heatmap_overlay), most suspicious first
    notes: list[str] = field(default_factory=list)          # plain-language explanation lines
    mode: str = "faces"                    # "faces" or "whole-frame" (no face found)
    n_sampled: int = 0                     # frames sampled from the video
    n_scored: int = 0                      # frames that were scored
    head: str = ""                         # which head produced this


# ----------------------------------------------------------------------------
# Pure helpers (no torch)
# ----------------------------------------------------------------------------
def aggregate(p: np.ndarray, mode: str = DEFAULT_AGG) -> float:
    """Combine per-frame fake probabilities into one video probability."""
    p = np.asarray(p, dtype=np.float64)
    if p.size == 0:
        raise ValueError("no frame scores to aggregate")
    if mode == "mean":
        return float(p.mean())
    if mode == "max":
        return float(p.max())
    if mode == "top20":
        k = max(1, int(np.ceil(0.2 * p.size)))
        return float(np.sort(p)[-k:].mean())
    raise ValueError(f"unknown aggregation mode {mode!r}; use one of {AGG_MODES}")


def suspicious_spans(times: list[float], p: list[float], thr: float = SUSPICIOUS, gap: float = 1.5):
    """Merge consecutive suspicious frames into (start_s, end_s) spans, for shading the timeline."""
    spans, start, last = [], None, None
    for t, v in zip(times, p):
        if v >= thr:
            if start is None:
                start = t
            elif t - last > gap:
                spans.append((start, last)); start = t
            last = t
    if start is not None:
        spans.append((start, last))
    return spans


FEW_FRAMES_SHARE = 0.25   # a flag backed by fewer suspicious frames than this gets a caution note


def _notes(p_video: float, p: np.ndarray, times: list[float], mode: str, n_sampled: int, agg: str) -> list[str]:
    lines = []
    what = "face" if mode == "faces" else "frame"
    if p_video >= 0.8:
        lines.append(f"The detector found strong traces of manipulation (video score {p_video:.2f} out of 1).")
    elif p_video >= 0.5:
        lines.append(f"The detector found some traces of manipulation (video score {p_video:.2f} out of 1).")
    elif p_video >= 0.2:
        lines.append(f"The detector found only weak traces of manipulation (video score {p_video:.2f} out of 1).")
    else:
        lines.append(f"The detector found no clear traces of manipulation (video score {p_video:.2f} out of 1).")
    share = float((p >= SUSPICIOUS).mean())
    lines.append(f"{share:.0%} of the {len(p)} analysed {what}s looked suspicious "
                 f"(video score = {'average of the most suspicious 20%' if agg == 'top20' else agg} of the frame scores).")
    if p_video >= 0.5 and share < FEW_FRAMES_SHARE:
        lines.append(f"Caution: this verdict rests on a few frames only. Most of the {what}s ({1 - share:.0%}) "
                     "looked normal, and a handful of blurry or odd frames can push the score up. Check the "
                     "top frames below before trusting it.")
    spans = suspicious_spans(times, list(p))
    if spans:
        a, b = max(spans, key=lambda s: s[1] - s[0])
        lines.append(f"The longest suspicious stretch is around {a:.1f}s to {b:.1f}s.")
    if mode == "whole-frame":
        lines.append("No face was found, so whole frames were analysed instead. This model was tested on face "
                     "videos; treat this result with extra caution.")
    if len(p) < n_sampled:
        lines.append(f"{n_sampled - len(p)} sampled frames had no clear face and were skipped.")
    if len(p) < 8:
        lines.append("Only a few frames could be analysed, so the score is less reliable.")
    lines.append("Heavy video compression can lower accuracy; a result near the middle should be checked by a person.")
    return lines


def fake_result(seconds: float = 20.0, fps: float = 2.0, seed: int = 0) -> VideoResult:
    """Dummy result for building the Video tab without models or videos."""
    rng = np.random.default_rng(seed)
    times = [round(t, 2) for t in np.arange(0, seconds, 1 / fps)]
    p = np.clip(0.25 + 0.5 * (np.sin(np.array(times) / 3) > 0.6) + rng.normal(0, 0.08, len(times)), 0, 1)
    pv = aggregate(p)
    score = int(round(100 * (1 - pv)))
    img = Image.new("RGB", (224, 224), (120, 120, 120))
    top = [(times[i], img, img) for i in np.argsort(p)[::-1][:N_TOP]]
    return VideoResult(score, pv, "Needs Human Review", "#F2A33A", times, p.round(3).tolist(), top,
                       ["Dummy result for UI development."], "faces", len(times), len(times), "dummy")


def demo_result(path: str, fps: float = 2.0, max_frames: int = 30, progress=None) -> VideoResult:
    """DEMO MODE: real frame sampling and face detection, but RANDOM scores (no model).
    Lets the whole Video tab be tried without PyTorch/CLIP. Scores are NOT a detection result."""
    from trust import heatmap_overlay, trust_score, verdict
    say = progress or (lambda f, t: None)
    say(0.1, "Finding faces (demo mode)...")
    frames = extract_faces(path, fps=fps, max_frames=max_frames)
    mode = "faces"
    if not frames:
        frames = extract_frames(path, fps=fps, max_frames=max_frames)
        mode = "whole-frame"
    if not frames:
        raise ValueError("Could not read any frame from this video.")
    rng = np.random.default_rng(abs(hash((len(frames), round(frames[-1].time, 1)))) % (2**32))
    t = np.array([f.time for f in frames])
    p = np.clip(0.22 + 0.55 * (np.sin(t / max(t.max(), 1) * 6) > 0.5) + rng.normal(0, 0.07, len(t)), 0.01, 0.99)
    pv = aggregate(p)
    score = trust_score(pv)
    v = verdict(score)
    top = []
    for i in np.argsort(p)[::-1][:N_TOP]:
        f = frames[int(i)]
        big = f.image_hi or f.image.resize((448, 448))
        grid = np.clip(p[int(i)] + rng.normal(0, 0.15, (3, 3)), 0, 1)
        top.append((f.time, f.image, heatmap_overlay(big, grid)))
    say(1.0, "Done")
    notes = ["DEMO MODE: the scores below are random numbers, not a detection result. Frame sampling and face "
             "detection are real; the AI model is not running."] + _notes(pv, p, list(t), mode, len(frames), DEFAULT_AGG)
    return VideoResult(score, pv, v.label, v.colour, [float(x) for x in t], [round(float(x), 4) for x in p],
                       top, notes, mode, len(frames), len(frames), "demo (random)")


# ----------------------------------------------------------------------------
# Real analysis
# ----------------------------------------------------------------------------
_DETECTOR = None


def _get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        from detector import Detector       # imports torch + open_clip; first call downloads CLIP weights
        _DETECTOR = Detector("cuda" if _cuda() else "cpu")
    # Every version written by train_video.py stays available. Checked on every call, so a model trained while the
    # app is already running shows up without a restart (the picker reads the disk, the detector must match it).
    from detector import load_our_head
    from video_models import list_video_models
    for m in list_video_models():
        if m.key not in _DETECTOR.heads:
            vh = load_our_head(m.key, m.key)
            if vh is not None:
                _DETECTOR.heads[m.key] = vh
    return _DETECTOR


def _cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def default_head_key(det) -> str:
    from video_models import latest_key
    k = latest_key()
    return k if k in det.heads else "ours_v3"


def score_crops(det, head_key: str, crops: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
    """One crop per frame -> (calibrated fake probability per frame, raw logit per frame)."""
    head = det.heads[head_key]
    patches = [head.prepare(c) for c in crops]
    logits = head.logits(det.encoder.encode(patches), patches)
    return head.calibrated(logits), logits


def _heatmaps(det, head_key: str, frames, idx: list[int]) -> list[tuple]:
    from detector import grid_boxes
    from trust import heatmap_overlay
    head = det.heads[head_key]
    out = []
    for i in idx:
        f = frames[i]
        big = f.image_hi or f.image.resize((448, 448))
        patches = [head.prepare(big.crop(b)) for b in grid_boxes(big.width, big.height, 3)]
        grid = head.calibrated(head.logits(det.encoder.encode(patches), patches)).reshape(3, 3)
        out.append((f.time, f.image, heatmap_overlay(big, grid)))
    return out


def analyze_video(path: str, head_key: str | None = None, agg: str | None = None,
                  fps: float = 2.0, max_frames: int = 30, detector_name: str = "yunet",
                  progress=None, auto_fallback: bool = True) -> VideoResult:
    """Analyse one video file. `progress(fraction, text)` is called while working (for the app).
    auto_fallback: a video without faces is scored by the Phase 1 image model when the chosen video head was trained
    on faces only (it is out of its depth on street scenes, landscapes or fully AI-generated footage)."""
    from trust import trust_score, verdict
    say = progress or (lambda f, t: None)

    say(0.05, "Finding faces...")
    frames = extract_faces(path, fps=fps, max_frames=max_frames, detector=detector_name)
    mode = "faces"
    if not frames:
        say(0.2, "No face found - using whole frames...")
        frames = extract_frames(path, fps=fps, max_frames=max_frames)
        mode = "whole-frame"
    if not frames:
        raise ValueError("Could not read any frame from this video.")
    n_sampled = len(frames) if mode == "whole-frame" else _n_sampled(path, fps, max_frames)

    say(0.35, "Loading model...")
    det = _get_detector()
    head_key = head_key or default_head_key(det)
    head = det.heads[head_key]
    switch_note = []
    if mode == "whole-frame" and auto_fallback and _face_only_head(head_key, head) and "ours_v3" in det.heads:
        switch_note = [f"No face was found, and the selected model ({head_key}) was trained on faces only, so its "
                       "score would not be reliable here. Whole frames were scored with the Phase 1 image model "
                       "(ours_v3) instead."]
        head_key, head = "ours_v3", det.heads["ours_v3"]

    say(0.5, f"Scoring {len(frames)} frames...")
    p, _ = score_crops(det, head_key, [f.image for f in frames])
    times = [f.time for f in frames]

    agg = agg or head.info.get("aggregation", DEFAULT_AGG)     # video head stores the mode chosen on val
    p_video = aggregate(p, agg)
    score = trust_score(p_video)
    v = verdict(score, head.bands)

    say(0.85, "Drawing heatmaps...")
    order = [int(i) for i in np.argsort(p)[::-1][:N_TOP]]
    top = _heatmaps(det, head_key, frames, order)
    say(1.0, "Done")
    return VideoResult(score, p_video, v.label, v.colour, times, [round(float(x), 4) for x in p], top,
                       switch_note + _notes(p_video, p, times, mode, n_sampled, agg), mode, n_sampled, len(frames),
                       head_key)


FACE_DATASETS = {"ffpp", "celebdf", "dfdc", "local"}      # datasets made of face crops


def _face_only_head(head_key: str, head) -> bool:
    """True for a video head trained on face crops only (so it should not score faceless frames)."""
    if not head_key.startswith("video_head_"):
        return False
    trained = set(head.info.get("train_datasets") or [])
    return bool(trained) and trained <= FACE_DATASETS


def _n_sampled(path: str, fps: float, max_frames: int) -> int:
    from video_frames import _sample_indices, video_info
    return len(_sample_indices(video_info(path), fps, max_frames)[0])


if __name__ == "__main__":
    import sys
    r = analyze_video(sys.argv[1], progress=lambda f, t: print(f"[{f:4.0%}] {t}"))
    print(f"\nTrust Score {r.video_score}/100 - {r.verdict}  ({r.mode}, {r.n_scored}/{r.n_sampled} frames, head={r.head})")
    for n in r.notes:
        print(" -", n)
