"""Download the ingredients dataset in YOLO format."""
import argparse
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COUNTS = {"train": 6352, "val": 1394, "test": 1112}


def download(rec, out):
    """Save one image and its label file."""
    stem = Path(rec["file"]).stem
    boxes = rec.get("annotations", {}).get("boxes", [])
    label = out / "labels" / rec["split"] / f"{stem}.txt"
    label.write_text("".join(f"{int(b[0])} " + " ".join(f"{v:.6f}" for v in b[1:]) + "\n" for b in boxes))
    image = out / "images" / rec["split"] / rec["file"]
    if image.exists():
        return True
    for attempt in range(4):
        try:
            with urllib.request.urlopen(rec["url"], timeout=30) as r:
                data = r.read()
            image.write_bytes(data)
            return True
        except OSError:
            time.sleep(2 ** attempt)
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="/content/ingredients")
    p.add_argument("--backup", default=None, help="tar file used to save and restore the dataset")
    p.add_argument("--limit", type=int, default=None, help="images per split, for quick tests")
    args = p.parse_args()
    out = Path(args.out)
    backup = Path(args.backup) if args.backup else None

    # Restore from backup
    if backup and backup.exists():
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "xf", str(backup), "-C", str(out)], check=True)
    # Download images
    else:
        with open(REPO_ROOT / "ingredients.ndjson") as f:
            records = [r for r in map(json.loads, f) if r["type"] == "image"]
        if args.limit:
            records = [r for s in COUNTS for r in [x for x in records if x["split"] == s][:args.limit]]
        for split in COUNTS:
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(64) as pool:
            ok = list(pool.map(lambda r: download(r, out), records))
        print(f"downloaded {sum(ok)} of {len(ok)} images")
        if not all(ok):
            raise SystemExit("Some downloads failed. Run this again.")
        if backup:
            backup.parent.mkdir(parents=True, exist_ok=True)
            part = backup.with_suffix(".part")
            subprocess.run(["tar", "cf", str(part), "-C", str(out), "images", "labels"], check=True)
            part.rename(backup)

    # Check counts
    for split, expected in COUNTS.items():
        n = len(list((out / "images" / split).glob("*.jpg")))
        print(f"{split}: {n} images")
        if not args.limit and n != expected:
            raise SystemExit(f"Expected {expected} {split} images")


if __name__ == "__main__":
    main()
