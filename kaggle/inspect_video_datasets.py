"""Verify Kaggle video-deepfake datasets from their public metadata, with no download.

Uses Kaggle's public (no-login) endpoints: dataset metadata and the paged file listing.
For each dataset it records owner, licence, size, downloads, file-type counts, top folders,
real/fake and per-source video counts (from folder names) and writes one JSON report.

    python kaggle/inspect_video_datasets.py omkarpphadtare/dfds-mtcnn reubensuju/celeb-df-v2 \
        --out docs/data_cards/verification.json
    python kaggle/inspect_video_datasets.py --search "celeb-df"      # list candidates
    python kaggle/inspect_video_datasets.py --local /kaggle/input/x  # inside a notebook

A file listing can only be read as far as Kaggle serves it; if it stops early the report says
"listing_complete": false and the counts are lower bounds. Nothing is guessed.
"""
import argparse
import csv
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

API = "https://www.kaggle.com/api/v1/datasets"
VIDEO = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE = {".jpg", ".jpeg", ".png"}


def _get(url: str) -> dict | list:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def csv_profile(ref: str, name: str, max_bytes: int = 3_000_000) -> dict:
    """Download one small csv (public endpoint, no login) and count its low-cardinality columns."""
    url = f"{API}/download/{ref}/{urllib.parse.quote(name, safe='')}"
    with urllib.request.urlopen(url, timeout=120) as r:
        raw = r.read(max_bytes + 1)
    if len(raw) > max_bytes:
        return {"skipped": f"larger than {max_bytes} bytes"}
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8", "replace"))))
    out = {"rows": len(rows), "columns": list(rows[0]) if rows else []}
    for col in out["columns"]:
        vals = Counter(r[col] for r in rows)
        if len(vals) <= 15:
            out[f"counts[{col}]"] = dict(vals)
    return out


def search(term: str, n: int = 10) -> list[dict]:
    q = urllib.parse.urlencode({"search": term, "sortBy": "votes", "pageSize": n})
    return [{"ref": d["ref"], "title": d["title"], "gb": round(d["totalBytes"] / 1e9, 2),
             "downloads": d["downloadCount"], "votes": d.get("voteCount"),
             "license": d["licenseName"], "updated": d["lastUpdated"][:10]}
            for d in _get(f"{API}/list?{q}")]


def _classify(name: str) -> tuple[str, str]:
    """(label, group) from a file path; label is real/fake/unknown, group the folder bucket."""
    parts = name.lower().split("/")
    label = "real" if "real" in parts or "original" in parts else "fake" if "fake" in parts else "unknown"
    return label, "/".join(parts[:3])


def inspect_remote(ref: str, max_pages: int = 600) -> dict:
    meta = _get(f"{API}/view/{ref}")
    files, token, pages = [], None, 0
    while pages < max_pages:
        q = {"pageSize": 200, **({"pageToken": token} if token else {})}
        try:
            page = _get(f"{API}/list/{ref}?{urllib.parse.urlencode(q)}")
        except Exception as e:  # keep what we have, say so
            print(f"{ref}: listing stopped at page {pages}: {e}", file=sys.stderr)
            break
        files += page.get("datasetFiles", [])
        token = page.get("nextPageToken") or None
        pages += 1
        if not token:
            break
    rep = _summarise(ref, meta, [(f["name"], f["totalBytes"], f.get("columns")) for f in files],
                     complete=not token and pages < max_pages)
    rep["csv_profiles"] = {}
    for n, size in [(f["name"], f["totalBytes"]) for f in files if f["name"].lower().endswith(".csv")][:4]:
        try:
            rep["csv_profiles"][n] = csv_profile(ref, n)
        except Exception as e:
            rep["csv_profiles"][n] = {"error": str(e)}
    return rep


def _summarise(ref, meta, files, complete) -> dict:
    ext = Counter(Path(n).suffix.lower() for n, _, _ in files)
    # video folders: a leaf folder of frames, or a video file, counts as one video
    labels, sources = Counter(), Counter()
    seen = set()
    for n, _, _ in files:
        p = Path(n)
        unit = str(p.parent) if p.suffix.lower() in IMAGE else n if p.suffix.lower() in VIDEO else None
        if unit and unit not in seen:
            seen.add(unit)
            lab, _ = _classify(n)
            labels[lab] += 1
            sources[p.parent.name.split("_")[0] if p.suffix.lower() in IMAGE else p.parent.name] += 1
    csvs = {n: c for n, _, c in files if n.lower().endswith(".csv")}
    return {
        "ref": ref, "title": meta.get("title"), "owner": meta.get("ownerRef") or meta.get("ownerName"),
        "license": meta.get("licenseName"), "size_gb": round(meta.get("totalBytes", 0) / 1e9, 2),
        "downloads": meta.get("downloadCount"), "votes": meta.get("voteCount"),
        "last_updated": (meta.get("lastUpdated") or "")[:10],
        "listing_complete": complete, "files_listed": len(files),
        "extensions": dict(ext.most_common(8)),
        "videos_or_frame_folders": len(seen), "by_label": dict(labels),
        "by_source_prefix": dict(sources.most_common(15)),
        "csv_files": {k: v for k, v in list(csvs.items())[:10]},
        "mentions_celebdf": any("celeb" in n.lower() for n, _, _ in files),
        "description_head": (meta.get("description") or "")[:600],
    }


def inspect_local(root: Path) -> dict:
    files = [(str(p.relative_to(root)).replace("\\", "/"), p.stat().st_size, None)
             for p in root.rglob("*") if p.is_file()]
    return _summarise(root.name, {"title": root.name, "totalBytes": sum(s for _, s, _ in files)},
                      files, True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("refs", nargs="*", help="owner/slug")
    ap.add_argument("--search")
    ap.add_argument("--local", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.search:
        print(json.dumps(search(a.search), indent=1))
        sys.exit()
    reports = []
    for r in ([] if a.local else a.refs):
        try:
            reports.append(inspect_remote(r))
        except Exception as e:
            reports.append({"ref": r, "error": str(e)})
    if a.local:
        reports = [inspect_local(a.local)]
    text = json.dumps(reports, indent=1, ensure_ascii=False)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
