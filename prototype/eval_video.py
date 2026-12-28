"""Seen vs unseen video evaluation  ->  the Phase 2 results table.

    python prototype/eval_video.py

Rows : Phase 1 image head v3 with NO retraining  |  every saved video model (video_head_v1, v2, ...)
Cols : one per dataset in the features (e.g. ffpp, celebdf, aivideo). For each model a dataset is either
       [seen]   the model trained on it -> scored on its TEST split only, or
       [unseen] never trained on -> scored on the whole dataset (this is the cross-dataset claim).
Reports frame-level AUC and video-level AUC for mean / max / top20 aggregation.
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
from video_models import BASELINE_LABEL, list_video_models  # noqa: E402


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
    ap.add_argument("--heads", default="", help="comma list of video head stems (default: all video_head_v*)")
    a = ap.parse_args()

    X, df = load_feats(Path(a.features))
    df = df[df.variant == "clean"]
    X = X[df.index.to_numpy()]
    df = df.reset_index(drop=True)
    datasets = sorted(df.dataset.unique())

    heads = {BASELINE_LABEL: ("ours_v3", load_head("our_head_v3"), [])}
    wanted = [h for h in a.heads.split(",") if h]
    for m in list_video_models():
        if not wanted or m.key in wanted:
            heads[f"{m.name}"] = (m.key, load_head(m.key), m.meta.get("train_datasets", []))

    res = {}
    for hname, (key, head, trained) in heads.items():
        res[hname] = {"stem": key, "trained_on": trained, "sets": {}}
        for ds in datasets:
            seen = ds in trained
            # a dataset the model trained on is scored on its TEST split only; any other dataset is wholly unseen
            m = ((df.dataset == ds) & (df.split == "test")).to_numpy() if seen else (df.dataset == ds).to_numpy()
            if m.sum() and df[m].label.nunique() == 2:
                r = evaluate(X[m], df[m], head)
                r["seen_in_training"] = seen
                res[hname]["sets"][ds] = r
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "video_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    print("\nVideo-level AUC. [seen] = the model trained on this dataset (test split only); [unseen] = never trained on it.")
    print("| Model | Aggregation | " + " | ".join(datasets) + " |")
    print("|---|---|" + "---|" * len(datasets))
    for h, info in res.items():
        chosen = heads[h][1][2].get("aggregation")
        for mode in AGG_MODES:
            cells = []
            for ds in datasets:
                r = info["sets"].get(ds)
                cells.append("—" if not r else f"{r['video'][mode]['auc']} [{'seen' if r['seen_in_training'] else 'unseen'}]")
            star = " (chosen on val)" if mode == chosen else ""
            print(f"| {h} | {mode}{star} | " + " | ".join(cells) + " |")
    print("\nFrame-level AUC:", {h: {d: r["frame_auc"] for d, r in info["sets"].items()} for h, info in res.items()})
    print("saved", RESULTS / "video_results.json")


if __name__ == "__main__":
    main()
