"""Fetch the frozen verifier training negatives and independent evaluation clips."""

import argparse
import csv
import hashlib
import io
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

from .accident_data import BASE
from .normal import download_members

ROOT = Path(__file__).parent / "v06"
KAGGLE = "https://api.kaggle.com/v1/datasets/download/"
SOURCES = {
    "unseen": BASE + "real_videos%2F",
    "highway": KAGGLE
    + "landrykezebou/hwid12-highway-incidents-detection-dataset/Video-Accident-Dataset%2Fnegative_samples%2F",
    "external": KAGGLE + "haradibots/accident-dataset-videos/output%2Fno_incident%2F",
}
FOLDERS = {"control": "unseen", "fresh": "unseen", "elevated": "highway", "excluded": "highway"}


def manifest(root=ROOT):
    with (root / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    if any(not re.fullmatch(r"[a-zA-Z0-9_.-]+\.mp4", r["name"]) for r in rows):
        raise ValueError("Unexpected file name")
    return rows


def fetch(root, row):
    name = row["name"]
    folder = FOLDERS.get(row["group"], row["group"])
    dest = root / folder / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Different content at {dest}")
        return
    for i in range(4):
        try:
            response = requests.get(SOURCES[folder] + quote(name), timeout=(20, 90))
            response.raise_for_status()
            data = response.content
            if data.startswith(b"PK"):
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    entries = z.infolist()
                    if len(entries) != 1 or entries[0].file_size > 256 * 1024**2:
                        raise ValueError(name)
                    data = z.read(entries[0])
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Unexpected digest for {name}")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            print(name, len(data), flush=True)
            return
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(2**i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--training", action="store_true", help="Only get the 64 hard negatives")
    parser.add_argument("--v07", action="store_true", help="Fetch the 260 first-trial clips")
    parser.add_argument(
        "--final", action="store_true", help="Fetch only the final v0.7 evaluation clips"
    )
    parser.add_argument("--v08", action="store_true", help="Fetch 128 v0.8 evaluation files")
    parser.add_argument(
        "--other-views",
        action="store_true",
        help="With --v08 also fetch the other 161 HWID12 negatives",
    )
    args = parser.parse_args()
    if args.other_views and not args.v08:
        parser.error("--other-views requires --v08")
    if args.v08 and (args.training or args.v07 or args.final):
        parser.error("Choose one cohort")
    if args.final and (args.training or args.v07):
        parser.error("Choose one cohort")
    if args.training and args.v07:
        parser.error("v0.7 holdout must not be used for training")
    if args.v08:
        selected = [
            r for r in manifest(ROOT.parent / "v08") if args.other_views or r["group"] != "excluded"
        ]
    elif args.final:
        selected = [r for r in manifest(ROOT.parent / "v07/final") if r["group"] != "excluded"]
    elif args.training:
        folder = args.root / "hard"
        folder.mkdir(exist_ok=True, parents=True)
        selected = [r for r in manifest() if r["group"] == "hard"]
        if not all((folder / r["name"]).is_file() for r in selected):
            download_members(folder, [r["name"] for r in selected])
    else:
        selected = [
            r
            for r in manifest(ROOT.parent / "v07" if args.v07 else ROOT)
            if r["group"] not in ("hard", "normal", "old")
        ]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda r: fetch(args.root, r), selected))
    print(len(selected), "verified")


if __name__ == "__main__":
    main()
