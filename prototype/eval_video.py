"""Seen vs unseen video evaluation  ->  the Phase 2 results table.

    python prototype/eval_video.py --seen ffpp --unseen celebdf

Rows : Phase 1 image head v3 with NO retraining  |  our video head (trained on the seen dataset)
Cols : frame-level AUC, video-level AUC and accuracy for mean / max / top20 aggregation,
       on the TEST split of the seen dataset and on the whole unseen dataset (Celeb-DF v2).
Nothing here is tuned on test: C, calibration and the chosen aggregation come from train_video.py (val only).
Writes results/video_results.json and prints a Markdown table to paste into PROJECT_ROADMAP.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from train_video import AGG_MODES, RESULTS, ROOT, WEIGHTS, load_feats, video_table  # noqa: E402


def load_head(stem: str):
    d = np.load(WEIGHTS / f"{stem}.npz")
    meta = json.loads((WEIGHTS / f"{stem}.json").read_text(encoding="utf-8"))
    return d["w"].astype(np.float32)[:768], float(d["b"]), meta


def evaluate(X, df, head) -> dict:
    w, b, meta = head
    logit = X @ w + b
    cal = meta.get("calibration")
    p = 1 / (1 + np.exp(-((cal["a"] * logit + cal["b"]) if cal else logit)))
    out = {"frame_auc": round(float(roc_auc_score(df.label, p)), 4), "n_frames": int(len(df)),
           "n_videos": int(df.video_id.nunique()), "video": {}}
    for m in AGG_MODES:
        v = video_table(df, p, m)
        out["video"][m] = {"auc": round(float(roc_auc_score(v.label, v.p)), 4),
                           "acc@0.5": round(float(((v.p >= 0.5) == (v.label == 1)).mean()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(ROOT / "data" / "features" / "video"))
    ap.add_argument("--seen", default="ffpp")
    ap.add_argument("--unseen", default="celebdf")
    ap.add_argument("--video-head", default="video_head", help="weights file stem of the trained video head")
    a = ap.parse_args()

    X, df = load_feats(Path(a.features))
    df = df[df.variant == "clean"]
    X = X[df.index.to_numpy()]
    df = df.reset_index(drop=True)
    sets = {
        f"{a.seen} test (seen)": (df.dataset == a.seen) & (df.split == "test"),
        f"{a.unseen} (unseen)": df.dataset == a.unseen,
    }
    heads = {"Phase 1 image head v3, no retraining": load_head("our_head_v3")}
    if (WEIGHTS / f"{a.video_head}.npz").exists():
        heads["Video head (trained on " + a.seen + ")"] = load_head(a.video_head)

    res = {}
    for hname, head in heads.items():
        res[hname] = {}
        for sname, mask in sets.items():
            m = mask.to_numpy()
            if m.sum() and df[m].label.nunique() == 2:
                res[hname][sname] = evaluate(X[m], df[m], head)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "video_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    chosen = {h: (heads[h][2].get("aggregation") if h.startswith("Video") else "mean") for h in heads}
    print("\n| Model | Aggregation | " + " | ".join(f"{s}, video AUC" for s in sets) + " |")
    print("|---|---|" + "---|" * len(sets))
    for h in heads:
        for m in AGG_MODES:
            cells = [str(res[h].get(s, {}).get("video", {}).get(m, {}).get("auc", "—")) for s in sets]
            star = " (chosen on val)" if m == chosen[h] and h.startswith("Video") else ""
            print(f"| {h} | {m}{star} | " + " | ".join(cells) + " |")
    print("\nFrame-level AUC:", {h: {s: r["frame_auc"] for s, r in res[h].items()} for h in res})
    print("saved", RESULTS / "video_results.json")


if __name__ == "__main__":
    main()
