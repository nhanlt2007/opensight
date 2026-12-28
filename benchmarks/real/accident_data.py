"""Download a fixed, label-stratified subset of real CCTV clips. No video enters Git."""

import argparse
import csv
import hashlib
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://api.kaggle.com/v1/datasets/download/picekl/accident/"
SHA = "a3d06073353a7fedff140b652d025135f017860a240cad693990f5288c6c0ec9"
TYPES = ["head-on", "rear-end", "sideswipe", "t-bone"]


def selection(root):
    data = (root / "metadata-real.csv").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected ACCIDENT metadata version")
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    result = []
    seen = set()
    for split, limit in [("train", 3), ("test", 12)]:
        for kind in TYPES:
            n = 0
            for r in sorted(rows, key=lambda obj: obj["path"]):
                source = r["path"].rsplit("_", 1)[0]
                if (
                    source in seen
                    or r["type"] != kind
                    or r["split_in_distribution"] != split
                    or float(r["accident_time"]) < 7
                ):
                    continue
                result.append(r)
                seen.add(source)
                n += 1
                if n == limit:
                    break
            if n != limit:
                raise ValueError((kind, n))
    return result


def download(root, extended=False):
    root.mkdir(exist_ok=True, parents=True)
    if not (root / "metadata-real.csv").exists():
        r = requests.get(BASE + "metadata-real.csv", timeout=45)
        r.raise_for_status()
        (root / "metadata-real.csv").write_bytes(r.content)

    def get(row):
        name = Path(row["path"]).name
        if not re.fullmatch(r"[a-zA-Z0-9_-]+\.mp4", name):
            raise ValueError(name)
        path = root / name
        if path.exists():
            return
        for attempt in range(3):
            try:
                r = requests.get(BASE + "real_videos%2F" + name, timeout=60)
                r.raise_for_status()
                if b"ftyp" not in r.content[:32]:
                    raise ValueError("Expected MP4")
                path.with_suffix(".part").write_bytes(r.content)
                path.with_suffix(".part").replace(path)
                return
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    if extended:
        from .cohort import cohorts

        clips = [r for group in cohorts(root) for r in group]
    else:
        clips = selection(root)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get, clips))
    print(f"{len(clips)} clips ready")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    download(args.root, args.extended)
