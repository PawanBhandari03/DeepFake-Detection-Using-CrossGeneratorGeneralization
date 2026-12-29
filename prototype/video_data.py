"""Video datasets -> face crops + splits.csv (Phase 2, data side).

    python prototype/video_data.py ffpp    --root D:/data/ffpp    --rule ffpp
    python prototype/video_data.py celebdf --root D:/data/celebdf --rule celebdf --test-only
    python prototype/video_data.py local   --root prototype/test_videos      # own clips, rule "stem"
    python prototype/video_data.py ready   --ready-meta metadata_mtcnn.csv   # READY-MADE crops (Kaggle dfds-mtcnn)

Expected folder layout:   <root>/real/*.mp4   and   <root>/fake/*.mp4   (sub-folders per method are fine).

It does three things:
  1. gives every video a source_id (the original real video it belongs to),
  2. assigns train / val / test BY source_id, so a real video and every fake made from it share a split
     (FF++ fakes are built from its real videos: splitting by video_id alone would leak),
  3. cuts the face crops into crops/<dataset>/<video_id>/*.jpg and appends the rows to data/video/splits.csv.

splits.csv columns:  video_id, source_id, dataset, label, split, crop_dir     (label 0 real / 1 fake)
Crops and splits.csv are gitignored; the data cards in docs/data_cards/ describe what was used.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
COLUMNS = ["video_id", "source_id", "dataset", "label", "split", "crop_dir"]
SPLITS_CSV = ROOT / "data" / "video" / "splits.csv"
RATIOS = (0.70, 0.15, 0.15)   # train / val / test


def list_videos(root: Path) -> list[tuple[Path, int]]:
    """(path, label) for every video under <root>/real (label 0) and <root>/fake (label 1)."""
    out = []
    for name, label in (("real", 0), ("fake", 1)):
        d = root / name
        if d.exists():
            out += [(p, label) for p in sorted(d.rglob("*")) if p.suffix.lower() in VIDEO_EXT]
    return out


def video_key(path: Path, label: int) -> str:
    """Unique video_id: fakes keep the method folder (fake/Deepfakes/001_870.mp4 -> Deepfakes_001_870)."""
    parent = path.parent.name if path.parent.name not in ("real", "fake") else ""
    return "_".join(x for x in (parent, path.stem) if x)


def raw_ids(path: Path, rule: str) -> list[str]:
    """Original-video ids a video is made from. FF++ fake '001_870' uses videos 001 and 870;
    Celeb-DF fake 'id0_id16_0000' uses identities id0 and id16; real / anything else: its own stem."""
    stem = path.stem
    if rule == "ffpp":
        return re.findall(r"\d+", stem)[:2] or [stem]
    if rule == "celebdf":
        return re.findall(r"id\d+", stem)[:2] or [stem]
    return [stem]


class _Groups:
    """Union-find: ids that appear together in one video end up in one group (one split)."""
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def assign_split(source_id: str, dataset: str, seed: int = 0, test_only: bool = False) -> str:
    """Deterministic split for a whole source group (stable even if more videos are added)."""
    if test_only:
        return "test"
    h = int(hashlib.md5(f"{seed}:{dataset}:{source_id}".encode()).hexdigest(), 16) % 10_000 / 10_000
    return "train" if h < RATIOS[0] else "val" if h < RATIOS[0] + RATIOS[1] else "test"


def build_table(dataset: str, root: Path, rule: str, test_only: bool, seed: int = 0) -> pd.DataFrame:
    """One row per video with source_id and split. No cropping yet."""
    vids = list_videos(root)
    if not vids:
        raise SystemExit(f"No videos found under {root}/real and {root}/fake")
    groups = _Groups()
    ids = {}
    for p, label in vids:
        ids[p] = [f"{dataset}:{i}" for i in raw_ids(p, rule)]
        for other in ids[p][1:]:
            groups.union(ids[p][0], other)
    rows = []
    for p, label in vids:
        src = groups.find(ids[p][0])
        vid = f"{dataset}_{video_key(p, label)}"
        rows.append(dict(video_id=vid, source_id=src, dataset=dataset, label=label,
                         split=assign_split(src, dataset, seed, test_only),
                         crop_dir=f"crops/{dataset}/{vid}", src_path=str(p)))
    return pd.DataFrame(rows)


def table_from_ready_metadata(meta: Path, crop_root: str, seed: int = 0) -> pd.DataFrame:
    """Table for ready-made crops (Kaggle dfds-mtcnn: metadata_mtcnn.csv, one folder of crops per video).

    FF-C23 rows  -> dataset "ffpp", split 70/15/15 by source group. A fake '283_313' uses real videos 283
                    and 313, so those ids are united; DeepFakeDetection names start with an actor id
                    ('15_25__talking...') and are grouped by that actor so they never mix with FF++ ids.
    Celeb-DF rows -> dataset "celebdf", every video in "test" (never trained on, never used for thresholds).
    """
    m = pd.read_csv(meta)
    groups, ids = _Groups(), {}
    for r in m.itertuples():
        stem = Path(r.original_file).stem
        if r.source == "Celeb-DF":
            ids[r.video_id] = [f"celebdf:{i}" for i in raw_ids(Path(r.original_file), "celebdf")]
        elif r.category == "DeepFakeDetection":
            actor = re.match(r"\d+", stem).group()
            ids[r.video_id] = [f"dfd:{actor}"]
        else:
            ids[r.video_id] = [f"ffpp:{i}" for i in raw_ids(Path(r.original_file), "ffpp")]
        for other in ids[r.video_id][1:]:
            groups.union(ids[r.video_id][0], other)
    rows = []
    for r in m.itertuples():
        ds = "celebdf" if r.source == "Celeb-DF" else "ffpp"
        src = groups.find(ids[r.video_id][0])
        rows.append(dict(video_id=r.video_id, source_id=src, dataset=ds, label=int(r.label),
                         split=assign_split(src, ds, seed, test_only=(ds == "celebdf")),
                         crop_dir=f"{crop_root}/{'fake' if r.label else 'real'}/{r.video_id}"))
    return pd.DataFrame(rows)


def check_no_leak(df: pd.DataFrame) -> None:
    """Fail loudly if one source_id lands in two splits (rule 1 of the plan)."""
    bad = df.groupby("source_id")["split"].nunique()
    if (bad > 1).any():
        raise SystemExit(f"Leakage: {list(bad[bad > 1].index[:5])} appear in several splits")
    dup = df["video_id"].duplicated()
    if dup.any():
        raise SystemExit(f"Duplicate video_id: {list(df.loc[dup, 'video_id'][:5])}")


def extract_crops(df: pd.DataFrame, fps: float, max_frames: int, whole_frame: bool) -> pd.DataFrame:
    """Cut crops for every video; drop videos where no face was found. Same settings for real and fake."""
    from video_frames import extract_faces, extract_frames
    kept = []
    for n, r in enumerate(df.itertuples(), 1):
        out = ROOT / r.crop_dir
        have = list(out.glob("*.jpg")) if out.exists() else []
        if not have:
            fn = extract_frames if whole_frame else extract_faces
            crops = fn(r.src_path, fps, max_frames)
            out.mkdir(parents=True, exist_ok=True)
            for c in crops:
                c.image.save(out / f"t{c.time:07.2f}_f{c.frame_index:06d}.jpg", quality=95)
            have = crops
        print(f"[{n}/{len(df)}] {r.video_id}: {len(have)} crops")
        if have:
            kept.append(r.Index)
    return df.loc[kept]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="name written to the dataset column: ffpp, celebdf, aivideo, local ... "
                                    "or 'ready' with --ready-meta")
    ap.add_argument("--root", help="folder with real/ and fake/")
    ap.add_argument("--ready-meta", type=Path, help="metadata csv of ready-made crops (mode 'ready')")
    ap.add_argument("--crop-root", default="deepfake_frames_3990_20f_mtcnn",
                    help="folder of ready-made crops, written in front of crop_dir")
    ap.add_argument("--rule", choices=["ffpp", "celebdf", "stem"], default="stem", help="how source_id is found")
    ap.add_argument("--test-only", action="store_true", help="every video goes to the test split (Celeb-DF)")
    ap.add_argument("--whole-frame", action="store_true", help="whole-frame crops (AI-generated video, no face)")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=30)
    ap.add_argument("--no-crops", action="store_true", help="only build the table (no cropping)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.dataset == "ready":
        if not a.ready_meta:
            raise SystemExit("mode 'ready' needs --ready-meta")
        df = table_from_ready_metadata(a.ready_meta, a.crop_root, a.seed)
        check_no_leak(df)
        SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
        if SPLITS_CSV.exists():                   # replace ffpp/celebdf rows, keep other datasets
            old = pd.read_csv(SPLITS_CSV)
            df = pd.concat([old[~old["dataset"].isin(df["dataset"].unique())], df], ignore_index=True)
        df.to_csv(SPLITS_CSV, index=False)
        print(f"{len(df)} videos -> {SPLITS_CSV}")
        print(df.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0).rename(columns={0: "real", 1: "fake"}))
        return
    if not a.root:
        raise SystemExit("--root is required")
    df = build_table(a.dataset, Path(a.root), a.rule, a.test_only, a.seed)
    check_no_leak(df)
    if not a.no_crops:
        df = extract_crops(df, a.fps, a.max_frames, a.whole_frame)
    df = df[COLUMNS]

    SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    if SPLITS_CSV.exists():                       # replace this dataset's rows, keep the others
        old = pd.read_csv(SPLITS_CSV)
        df = pd.concat([old[old["dataset"] != a.dataset], df], ignore_index=True)
    df.to_csv(SPLITS_CSV, index=False)
    mine = df[df["dataset"] == a.dataset]
    print(f"\n{a.dataset}: {len(mine)} videos -> {SPLITS_CSV}")
    print(mine.groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns={0: "real", 1: "fake"}))


if __name__ == "__main__":
    main()
