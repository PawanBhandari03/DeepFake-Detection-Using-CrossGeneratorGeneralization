"""Rebuild the small result files from the text a Kaggle run printed (no file download needed).

    python prototype/restore_results.py kaggle_log.txt

Paste the Kaggle log (everything between '=== RESULTS' and '##### END #####') into a text file and pass its path.
Files named video_head_v*  go to prototype/weights/, video_train_v* and video_results.json go to prototype/results/.
An existing file is never overwritten.
"""
import base64, re, sys
from pathlib import Path

HERE = Path(__file__).parent


def main(path: str) -> None:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    parts = re.split(r"##### FILE (\S+) \((\d+) bytes\) base64 #####", text)
    n = 0
    for name, size, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        body = body.split("##### END #####")[0]
        raw = base64.b64decode("".join(body.split()))
        if len(raw) != int(size):
            raise SystemExit(f"{name}: got {len(raw)} bytes, expected {size} - the paste is incomplete")
        dest = HERE / ("weights" if name.startswith("video_head_") else "results")
        dest.mkdir(exist_ok=True)
        if (dest / name).exists():
            print("skip (exists):", name)
            continue
        (dest / name).write_bytes(raw)
        print("wrote", dest / name)
        n += 1
    print(n, "files restored")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
