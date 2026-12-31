"""Screen new OTA windows against 270 previous TAU videos using small thumbnails."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .pair_report import rows

ROOT = Path(__file__).parent / "v21"


def thumb(im):
    return cv2.cvtColor(cv2.resize(im, (48, 27), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def previous(folder, path, item):
    dst = folder / (item["sha256"] + ".npy")
    if dst.exists():
        return dst
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            frames.append(thumb(im))
        if not frames or abs(len(frames) - cap.get(7)) > 2:
            raise ValueError(path)
    finally:
        cap.release()
    np.save(dst, np.stack(frames))
    return dst


def run(args):
    root = (
        ROOT.parent / "v24"
        if args.v24
        else ROOT.parent / "v23"
        if args.v23
        else ROOT.parent / "v22"
        if args.v22
        else ROOT
    )
    args.cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    media = {p.name: p for folder in args.prior for p in folder.glob("*.mp4")}
    clips = sorted(
        [
            r
            for ref in ("v13/round_plan", "v13/check", "v14/holdout", "v14/openings")
            for r in rows(ROOT.parent / (ref + ".csv"))
            if r["name"].endswith(".mp4")
        ],
        key=lambda r: r["name"],
    )
    with ThreadPoolExecutor(args.jobs) as pool:
        paths = list(pool.map(lambda r: previous(args.cache, media[r["name"]], r), clips))
    arrays = [np.load(path, allow_pickle=False) for path in paths]
    offsets = np.cumsum([0] + [len(a) for a in arrays])
    reference = np.concatenate(arrays).astype(np.int16)
    with args.output.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "prior", "index", "mad", "sequence_mad"])
        for r in rows(root / "carmel.csv") + (
            [] if args.v24 or args.v22 or args.v23 else rows(root / "events.csv")
        ):
            folder = args.windows / r["name"]
            center = int(r["first"]) + 100
            frames = {
                z: thumb(cv2.imread(str(folder / f"{center + z}.jpg"))).astype(np.int16)
                for z in (-4, -2, 0, 2, 4)
            }
            distances = np.concatenate(
                [
                    abs(reference[i : i + 2048] - frames[0]).mean((1, 2))
                    for i in range(0, len(reference), 2048)
                ]
            )
            k = int(distances.argmin())
            i = int(np.searchsorted(offsets, k, side="right") - 1)
            seq = [
                abs(reference[k + z] - v).mean()
                for z, v in frames.items()
                if offsets[i] <= k + z < offsets[i + 1]
            ]
            w.writerow([r["name"], clips[i]["name"], k - offsets[i], distances[k], np.mean(seq)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("windows", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prior", type=Path, nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=2)
    versions = p.add_mutually_exclusive_group()
    versions.add_argument("--v22", action="store_true")
    versions.add_argument("--v23", action="store_true")
    versions.add_argument("--v24", action="store_true")
    run(p.parse_args())
