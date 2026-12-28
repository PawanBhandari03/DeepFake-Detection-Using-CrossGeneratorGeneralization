"""Check many videos at once and score them against their true labels.

    python prototype/check_videos.py "C:/Users/Rahul/OneDrive/Desktop/Video dataset"
    python prototype/check_videos.py <folder> --head video_head_v1 --max-frames 20

Scans the folder (and sub-folders) for videos. The TRUE label of each video comes from its folder name or its
file name:
    real/ , "real" in name                          -> real
    fake/ , deepfake, faceswap, face_swap           -> fake      (face-swap / manipulated)
    aivideo/ , gemini, veo, sora, kling, runway,
    generated, "ai_"                                -> aivideo   (fully AI-generated)
    anything else (e.g. "WhatsApp Video ...")       -> unknown   (add --default-label real if they are all real)
Results are cached in prototype/results/video_check_results.json (by file name + size + model), so re-running only
analyses NEW videos. Prints a table and a summary:  caught / uncertain ("Needs Human Review") / missed.
This is a quick sanity check, not a benchmark: do not tune the model on it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
RESULTS = HERE / "results" / "video_check_results.json"
EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
AI_WORDS = ("aivideo", "gemini", "veo", "sora", "kling", "runway", "generated", "ai_", "_ai", "midjourney", "pika")
FAKE_WORDS = ("fake", "deepfake", "faceswap", "face_swap", "face-swap")


def infer_label(path: Path, root: Path, default: str) -> str:
    text = "/".join(path.relative_to(root).parts).lower()
    if any(w in text for w in AI_WORDS):
        return "aivideo"
    if any(w in text for w in FAKE_WORDS):
        return "fake"
    if re.search(r"(^|[/_\- ])real", text):
        return "real"
    return default


def outcome(label: str, verdict: str) -> str:
    """real should be Authentic; fake/aivideo should be flagged. 'Needs Human Review' = uncertain."""
    if label == "unknown":
        return "-"
    if verdict == "Needs Human Review":
        return "uncertain"
    authentic = verdict == "Likely Authentic"
    return "correct" if authentic == (label == "real") else "WRONG"


def analyse(path: Path, head: str | None, max_frames: int) -> dict:
    import video_detector as vd
    t = time.time()
    r = vd.analyze_video(str(path), head_key=head, max_frames=max_frames)
    p = np.array(r.frame_p_fake)
    k = max(1, int(np.ceil(0.2 * len(p))))
    return {
        "mode": r.mode, "n_frames": len(p), "head": r.head, "trust": r.video_score, "verdict": r.verdict,
        "p_video": round(r.p_fake, 3), "p_mean": round(float(p.mean()), 3), "p_median": round(float(np.median(p)), 3),
        "p_max": round(float(p.max()), 3), "p_top20": round(float(np.sort(p)[-k:].mean()), 3),
        "share_suspicious": round(float((p >= 0.5).mean()), 3),
        "frame_p_fake": [round(float(x), 3) for x in p], "seconds": round(time.time() - t, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--head", default=None, help="model key, e.g. video_head_v1 (default: newest, else Phase 1 v3)")
    ap.add_argument("--max-frames", type=int, default=30)
    ap.add_argument("--default-label", default="unknown", choices=["real", "fake", "aivideo", "unknown"])
    ap.add_argument("--force", action="store_true", help="re-analyse even if cached")
    a = ap.parse_args()

    root = Path(a.folder)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"no videos found in {root}")
    cache = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    rows = []
    for i, f in enumerate(files, 1):
        label = infer_label(f, root, a.default_label)
        key = f"{f.name}|{f.stat().st_size}|{a.head or 'default'}|{a.max_frames}"
        if key in cache and not a.force:
            rec = cache[key]
            tag = "cached"
        else:
            print(f"[{i}/{len(files)}] analysing {f.name} ...", flush=True)
            try:
                rec = analyse(f, a.head, a.max_frames)
            except Exception as e:                                   # one bad file must not stop the batch
                print(f"    FAILED: {e}", flush=True)
                continue
            tag = f"{rec['seconds']:.0f}s"
        rec["label"] = label
        rec["file"] = f.name
        cache[key] = rec
        RESULTS.parent.mkdir(exist_ok=True)
        RESULTS.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        rows.append(rec)
        few = rec["verdict"] != "Likely Authentic" and rec["share_suspicious"] < 0.25
        print(f"    {f.name[:44]:44} {label:8} trust {rec['trust']:3} {rec['verdict']:34} {outcome(label, rec['verdict']):9} "
              f"mean {rec['p_mean']:.2f} med {rec['p_median']:.2f} top20 {rec['p_top20']:.2f} "
              f"[{rec['mode']}, {rec['n_frames']} fr, {tag}]" + ("  <- flag rests on few frames" if few else ""), flush=True)

    print("\n=== Summary (this folder) ===")
    for lab in ("real", "fake", "aivideo", "unknown"):
        g = [r for r in rows if r["label"] == lab]
        if not g:
            continue
        if lab == "unknown":
            print(f"unknown: {len(g)} videos (no label - cannot score)")
            continue
        c = [outcome(lab, r["verdict"]) for r in g]
        good = "Authentic" if lab == "real" else "flagged"
        print(f"{lab:8} {len(g):2} videos: {c.count('correct')} {good} (correct), {c.count('uncertain')} uncertain, "
              f"{c.count('WRONG')} wrong")
    print("saved", RESULTS)


if __name__ == "__main__":
    main()
