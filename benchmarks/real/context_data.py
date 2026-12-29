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
FOLDERS = {
    "control": "unseen",
    "fresh": "unseen",
    "elevated": "highway",
    "excluded": "highway",
    "street": "highway",
    "lowlight": "highway",
}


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
    parser.add_argument(
        "--v09-final", action="store_true", help="Fetch 162 v0.9 second trial videos"
    )
    parser.add_argument(
        "--v09-check", action="store_true", help="Fetch the 111 v0.9 release test videos"
    )
    parser.add_argument("--v11", action="store_true", help="Fetch 173 ACCIDENT videos for 0.11")
    parser.add_argument("--v10", action="store_true", help="Fetch 159 development videos for 0.10")
    parser.add_argument(
        "--v10-final", action="store_true", help="Fetch 163 release test videos for 0.10"
    )
    parser.add_argument(
        "--viewpoint", action="store_true", help="Fetch the 737 earlier training views"
    )
    parser.add_argument("--v09", action="store_true", help="Fetch all 202 v0.9 independent videos")
    parser.add_argument(
        "--approach",
        action="store_true",
        help="Fetch the 720 older clips for training into v06, first and final",
    )
    args = parser.parse_args()
    if (
        sum(
            [
                args.v11,
                args.v10_final,
                args.viewpoint,
                args.v10,
                args.v09_check,
                args.v09_final,
                args.v09,
                args.approach,
                args.v08,
                args.final,
                args.v07,
                args.training,
            ]
        )
        > 1
    ):
        parser.error("Choose one cohort")
    if args.viewpoint:
        from .encounter_report import HISTORY

        tasks = [
            (args.root / version, r)
            for version in HISTORY
            for r in manifest(ROOT.parent / version)
            if r["group"] in ("street", "elevated", "excluded", "lowlight")
        ]
        if len(tasks) != 737:
            raise ValueError("Unexpected viewpoint manifest")
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda item: fetch(*item), tasks))
        print(len(tasks), "verified")
        return
    if args.approach:
        directories = {"v06": "v06", "v07": "first", "v07/final": "final"}
        with (ROOT.parent / "v09" / "fit.csv").open() as f:
            plan = list(csv.DictReader(f))
        tasks = []
        for version, folder in directories.items():
            subset = {r["clip"] for r in plan if r["version"] == version}
            tasks.extend(
                (args.root / folder, r)
                for r in manifest(ROOT.parent / version)
                if r["name"] in subset
            )
        if len(tasks) != 720:
            raise ValueError("Unexpected training manifest")
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda item: fetch(*item), tasks))
        print(len(tasks), "verified")
        return
    if args.other_views and not args.v08:
        parser.error("--other-views requires --v08")
    if args.v11:
        selected = [dict(r, group="fresh") for r in manifest(ROOT.parent / "v11")]
    elif args.v10_final:
        selected = manifest(ROOT.parent / "v10/final")
    elif args.v10:
        selected = manifest(ROOT.parent / "v10")
    elif args.v09_check:
        selected = manifest(ROOT.parent / "v09" / "check")
    elif args.v09_final:
        selected = manifest(ROOT.parent / "v09" / "final")
    elif args.v09:
        selected = manifest(ROOT.parent / "v09")
    elif args.v08:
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
