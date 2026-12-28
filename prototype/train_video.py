"""Train the video head from features extracted by kaggle/video_extract/video_extract.py.

    python prototype/train_video.py                      # FaceForensics++ train -> video_head
    python prototype/train_video.py --train-dataset ffpp --features data/features/video

What it does (all choices are made on the VALIDATION split, never on test):
  1. L2-normalised frozen-CLIP features -> logistic regression on train frames (clean + compression-augmented).
  2. C chosen by video-level AUC on val.
  3. Platt scaling (a, b) fitted on val frame logits  ->  calibrated frame probability.
  4. Aggregation (mean / max / top20) chosen by video-level val AUC.
  5. Verdict bands (P_REAL, P_AI) chosen on val video probabilities, same targets as calibrate_v3.py.
Writes prototype/weights/video_head_v<N>.npz + .json (same format as the image heads) and results/video_train_v<N>.json.
N is the next free version number: an old model is NEVER overwritten, so every version stays in the app's picker.

Examples:
    python prototype/train_video.py --train-datasets ffpp                       # v1: face-swap videos
    python prototype/train_video.py --train-datasets ffpp,aivideo --parent video_head_v1 \
        --description "v1 + AI-generated videos (Sora/Veo/Gemini)"              # v2: new data, v1 stays
    python prototype/train_video.py --train-datasets ffpp --holdout aivideo     # proof model: aivideo never seen
Videos are never split across train/val/test, and `source_id` groups a real video with the fakes made from it
(split by source in splits.csv) - this script just checks that no video or source crosses splits.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from video_models import next_version  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = Path(__file__).parent / "weights"
RESULTS = Path(__file__).parent / "results"
AGG_MODES = ("mean", "max", "top20")
TARGET_REAL_AS_AI = 0.03
TARGET_AI_AS_REAL = 0.10


def load_feats(folder: Path) -> tuple[np.ndarray, pd.DataFrame]:
    files = sorted(glob.glob(str(folder / "feats_[0-9][0-9][0-9].npz")))
    if not files:
        raise FileNotFoundError(f"no feats_*.npz in {folder}")
    X, rows = [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        X.append(d["feats"])
        rows.append(pd.DataFrame({k: d[k] for k in d.files if k != "feats"}))
    X = np.concatenate(X).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X, pd.concat(rows, ignore_index=True)


def check_no_leakage(df: pd.DataFrame) -> None:
    """A video, and a source, must live in exactly one split."""
    for col in ("video_id", "source_id"):
        n = df.groupby(col).split.nunique()
        bad = n[n > 1]
        if len(bad):
            sys.exit(f"LEAKAGE: {len(bad)} {col}s appear in more than one split, e.g. {list(bad.index[:3])}")


def agg(p: np.ndarray, mode: str) -> float:
    if mode == "mean":
        return float(np.mean(p))
    if mode == "max":
        return float(np.max(p))
    k = max(1, int(np.ceil(0.2 * len(p))))           # top20
    return float(np.sort(p)[-k:].mean())


def video_table(df: pd.DataFrame, p: np.ndarray, mode: str) -> pd.DataFrame:
    """One row per video: label + aggregated fake probability."""
    t = df[["video_id", "label"]].assign(p=p)
    return t.groupby("video_id").agg(label=("label", "first"), p=("p", lambda s: agg(s.to_numpy(), mode))).reset_index()


def video_auc(df, p, mode) -> float:
    v = video_table(df, p, mode)
    return float(roc_auc_score(v.label, v.p)) if v.label.nunique() == 2 else float("nan")


def fit(X, y, C):
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)
    return clf.coef_[0].astype(np.float32), float(clf.intercept_[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(ROOT / "data" / "features" / "video"))
    ap.add_argument("--train-datasets", default="ffpp",
                    help="comma list of dataset names (column `dataset`) used for train/val, e.g. ffpp,aivideo")
    ap.add_argument("--holdout", default="", help="comma list of datasets deliberately kept out (recorded as 'unseen')")
    ap.add_argument("--parent", default="", help="earlier model this one updates, e.g. video_head_v1 (recorded only)")
    ap.add_argument("--description", default="", help="one line: what is new in this version")
    ap.add_argument("--name", default="", help="override the file stem (default video_head_v<next>); refuses to overwrite")
    a = ap.parse_args()

    X, df = load_feats(Path(a.features))
    check_no_leakage(df)
    datasets = [d.strip() for d in a.train_datasets.split(",") if d.strip()]
    holdout = [d.strip() for d in a.holdout.split(",") if d.strip()]
    if set(datasets) & set(holdout):
        sys.exit("a dataset cannot be both trained on and held out")
    ds = df.dataset.isin(datasets)
    tr = (ds & (df.split == "train")).to_numpy()
    va = (ds & (df.split == "val") & (df.variant == "clean")).to_numpy()
    if tr.sum() == 0 or va.sum() == 0:
        sys.exit("no train or val rows for datasets " + a.train_datasets)
    print(f"train {tr.sum()} crops ({df[tr].video_id.nunique()} videos) | val {va.sum()} crops ({df[va].video_id.nunique()} videos)")

    best = None
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        w, b = fit(X[tr], df.label[tr].to_numpy(), C)
        s = np.mean([video_auc(df[va], (X[va] @ w + b), m) for m in AGG_MODES])
        print(f"  C={C}: val video AUC (mean over aggregations) {s:.4f}")
        if best is None or s > best[0]:
            best = (s, C, w, b)
    _, C, w, b = best

    dv, lv = df[va], X[va] @ w + b
    platt = LogisticRegression(C=1e6).fit(lv.reshape(-1, 1), dv.label)
    pa, pb = float(platt.coef_[0][0]), float(platt.intercept_[0])
    pv = 1 / (1 + np.exp(-(pa * lv + pb)))

    aucs = {m: video_auc(dv, pv, m) for m in AGG_MODES}
    mode = max(aucs, key=lambda m: (round(aucs[m], 4), m == "top20"))      # tie -> prefer top20
    print("val video AUC by aggregation:", {m: round(v, 4) for m, v in aucs.items()}, "-> chosen:", mode)

    vt = video_table(dv, pv, mode)
    p_ai = max(float(np.quantile(vt[vt.label == 0].p, 1 - TARGET_REAL_AS_AI)), 0.5)
    p_real = min(float(np.quantile(vt[vt.label == 1].p, TARGET_AI_AS_REAL)), 0.5)
    print(f"Platt a={pa:.3f} b={pb:.3f} | P_AI={p_ai:.3f} P_REAL={p_real:.3f} "
          f"-> Trust >= {round(100 * (1 - p_real))} authentic, <= {round(100 * (1 - p_ai))} manipulated")

    WEIGHTS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    version = next_version()
    stem = a.name or f"video_head_v{version}"
    if (WEIGHTS / f"{stem}.npz").exists():
        sys.exit(f"{stem}.npz already exists - old models are never overwritten")
    trained_on = ", ".join(datasets) + " (clean + compression-augmented); Platt + bands fitted on their val split"
    if holdout:
        trained_on += "; never seen: " + ", ".join(holdout)
    np.savez(WEIGHTS / f"{stem}.npz", w=w, b=np.float32(b),
             freq_mean=np.zeros(64, np.float32), freq_std=np.ones(64, np.float32))
    (WEIGHTS / f"{stem}.json").write_text(json.dumps({
        "name": f"Video model v{version}" + (f" - {a.description}" if a.description else ""),
        "description": a.description or "CLIP + logistic regression on face/frame crops",
        "trained_on": trained_on, "version": version, "parent": a.parent or None,
        "train_datasets": datasets, "held_out": holdout, "created": date.today().isoformat(),
        "normalize_features": True, "use_frequency": False, "jpeg_quality": 95, "regularization_C": C,
        "aggregation": mode,
        "calibration": {"a": pa, "b": pb, "p_real": p_real, "p_ai": p_ai},
    }, indent=1), encoding="utf-8")
    (RESULTS / f"video_train_v{version}.json").write_text(json.dumps({
        "stem": stem, "train_datasets": datasets, "held_out": holdout, "parent": a.parent or None, "C": C,
        "aggregation": mode, "val_video_auc": aucs, "platt": [pa, pb], "p_real": p_real, "p_ai": p_ai,
        "n_train_videos": int(df[tr].video_id.nunique()), "n_val_videos": int(dv.video_id.nunique()),
    }, indent=1), encoding="utf-8")
    print("saved", WEIGHTS / f"{stem}.npz", f"(version {version}; older versions untouched)")


if __name__ == "__main__":
    main()
