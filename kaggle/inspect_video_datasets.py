"""Inspect Kaggle video-deepfake datasets BEFORE using them (run in a Kaggle notebook, not on the laptop).

Prints, per dataset: size, file-type counts, top folders, csv columns and label counts.
Usage in a Kaggle notebook (add the datasets via "Add Input"):
    !python inspect_video_datasets.py /kaggle/input/dfds-mtcnn /kaggle/input/ff-c23
"""
import sys
from collections import Counter
from pathlib import Path

VIDEO = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE = {".jpg", ".jpeg", ".png"}


def inspect(root: Path) -> None:
    files = [p for p in root.rglob("*") if p.is_file()]
    ext = Counter(p.suffix.lower() for p in files)
    gb = sum(p.stat().st_size for p in files) / 1e9
    print(f"\n=== {root.name}: {len(files)} files, {gb:.2f} GB")
    print("extensions:", dict(ext.most_common(8)))
    print("videos:", sum(ext[e] for e in VIDEO), " images:", sum(ext[e] for e in IMAGE))
    top = Counter(p.relative_to(root).parts[0] for p in files if len(p.relative_to(root).parts) > 1)
    print("top folders:", dict(top.most_common(10)))
    for csv in list(root.rglob("*.csv"))[:3]:
        try:
            import pandas as pd
            df = pd.read_csv(csv)
        except Exception as e:  # report, do not hide
            print(f"csv {csv.name}: could not read ({e})")
            continue
        print(f"csv {csv.name}: {len(df)} rows, columns {list(df.columns)}")
        for col in df.columns:
            if df[col].nunique() <= 10:
                print(f"  {col}: {df[col].value_counts().to_dict()}")
    hits = [p.name for p in files if "celeb" in str(p).lower()][:5]
    if hits:
        print("WARNING: Celeb-DF-looking names found (test only, drop from training):", hits)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        inspect(Path(arg))
