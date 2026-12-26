"""Registry of video models (heads). No torch needed.

Every trained video head is a pair of files in prototype/weights/:
    video_head_v1.npz + video_head_v1.json,  video_head_v2.npz + video_head_v2.json, ...
Training never overwrites an old version: train_video.py always writes the next number, so every
earlier model stays available in the app's model picker (same idea as our_head_v1/v2/v3 for images).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

WEIGHTS = Path(__file__).parent / "weights"
PATTERN = re.compile(r"^video_head_v(\d+)$")
BASELINE_KEY = "ours_v3"
BASELINE_LABEL = "Phase 1 image model v3 (no video training)"


@dataclass
class VideoModelInfo:
    key: str            # file stem, also the key in Detector.heads
    version: int
    name: str
    trained_on: str
    description: str
    meta: dict


def list_video_models(weights: Path = WEIGHTS) -> list[VideoModelInfo]:
    """All trained video heads, oldest first."""
    out = []
    for npz in weights.glob("video_head_v*.npz"):
        m = PATTERN.match(npz.stem)
        meta_path = npz.with_suffix(".json")
        if not m or not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        out.append(VideoModelInfo(npz.stem, int(m.group(1)), meta.get("name", npz.stem),
                                  meta.get("trained_on", ""), meta.get("description", ""), meta))
    return sorted(out, key=lambda v: v.version)


def next_version(weights: Path = WEIGHTS) -> int:
    models = list_video_models(weights)
    return models[-1].version + 1 if models else 1


def latest_key(weights: Path = WEIGHTS) -> str:
    """Default model: newest video head, or the Phase 1 baseline if none is trained yet."""
    models = list_video_models(weights)
    return models[-1].key if models else BASELINE_KEY


def choices(weights: Path = WEIGHTS) -> dict[str, str]:
    """key -> label for the model picker, newest first, baseline last."""
    out = {m.key: m.name for m in reversed(list_video_models(weights))}
    out[BASELINE_KEY] = BASELINE_LABEL
    return out
