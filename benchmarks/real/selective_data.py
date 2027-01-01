"""Prepare only the selected OTA windows from local archives or screen for reused footage."""

import argparse
import csv
import hashlib
import tarfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .pair_report import rows

ROOT = Path(__file__).parent / "v17"


def prepare(archives, output, *, windows=None):
    groups = defaultdict(list)
    if windows is None:
        windows = rows(ROOT / "carmel.csv")
        if ROOT.name == "v21":
            windows += rows(ROOT / "events.csv")
    for r in windows:
        groups[r["camera"]].append(r)
    for camera, windows in groups.items():
        folder = archives / camera / "testdata"
        labels = [
            (int(r["start_timestamp"]), int(r["end_timestamp"]), r["label"])
            for r in rows(folder / "anomaly-labels.csv")
        ]
        needed = {}
        files = defaultdict(dict)
        by_window = defaultdict(list)
        for r in windows:
            anchor = int(r["anchor_ms"])
            if r["label"] == "0":
                valid = not any(
                    start <= anchor + 16000 and end >= anchor - 16000 for start, end, _ in labels
                )
            else:
                valid = any(start == anchor and label == r["label"] for start, _, label in labels)
            if not valid:
                raise ValueError(r["name"])
            for k in range(int(r["first"]), int(r["last"]) + 1):
                if k in needed:
                    raise ValueError("Overlapping windows")
                needed[k] = r
        with (folder / "index.csv").open() as f:
            for k, row in enumerate(csv.DictReader(f)):
                if k not in needed:
                    continue
                r = needed[k]
                t = row["timestamp_utc_ms"]
                if row["shard"] != r["shard"] or (
                    k == int(r["first"]) + 100 and t != r["anchor_ms"]
                ):
                    raise ValueError((camera, k))
                files[r["shard"]][row["filename"]] = (r["name"], k)
                by_window[r["name"]].append((k, t))
        for r in windows:
            if len(by_window[r["name"]]) != 200:
                raise ValueError(r["name"])
            (output / r["name"]).mkdir(parents=True, exist_ok=True)
        for shard, members in files.items():
            with tarfile.open(folder / "frames_shards" / shard, "r:") as archive:
                for member in archive:
                    if member.name not in members:
                        continue
                    if not member.isfile() or member.size > 4_000_000:
                        raise ValueError(member.name)
                    name, key = members.pop(member.name)
                    (output / name / f"{key}.jpg").write_bytes(archive.extractfile(member).read())
            if members:
                raise ValueError(shard)
        for r in windows:
            path = output / r["name"]
            digest = hashlib.sha256()
            for key, t in by_window[r["name"]]:
                digest.update(t.encode())
                digest.update((path / f"{key}.jpg").read_bytes())
            if digest.hexdigest() != r["sha256"]:
                raise ValueError(path)
            with (path / "times.csv").open("w") as f:
                csv.writer(f).writerows(by_window[r["name"]])


def thumb(im):
    return cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (48, 27), interpolation=cv2.INTER_AREA
    ).astype("float32")


def nearest(road, folders, output):
    """Screen for shared content, not proof of independence after a negative result."""
    files = {p.name: p for folder in folders for p in folder.glob("*.mp4")}
    inputs = [
        r
        for ref in ("v13/round_plan", "v13/check", "v14/holdout", "v14/openings")
        for r in rows(ROOT.parent / (ref + ".csv"))
        if r["name"].endswith(".mp4")
    ]
    old = []
    index = []
    for r in sorted(inputs, key=lambda r: r["name"]):
        name = r["name"]
        path = files[name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(name)
        cap = cv2.VideoCapture(str(path))
        i = 0
        try:
            while True:
                ok, x = cap.read()
                if not ok:
                    break
                old.append(thumb(x))
                index.append((name, i))
                i += 1
            if i == 0:
                raise ValueError(path)
        finally:
            cap.release()
    a = np.stack(old)
    with output.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "prior", "index", "mad", "sequence_mad"])
        for r in rows(ROOT / "carmel.csv"):
            path = road / r["name"]
            center = int(r["first"]) + 100
            frames = {
                z: thumb(cv2.imread(str(path / f"{center + z}.jpg"))) for z in (-4, -2, 0, 2, 4)
            }
            dist = np.concatenate(
                [abs(a[i : i + 1024] - frames[0]).mean((1, 2)) for i in range(0, len(a), 1024)]
            )
            k = int(dist.argmin())
            name, j = index[k]
            seq = [
                abs(a[k + z] - v).mean()
                for z, v in frames.items()
                if 0 <= k + z < len(a) and index[k + z][0] == name
            ]
            w.writerow([r["name"], name, j, dist[k], np.mean(seq)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("windows", type=Path)
    p.add_argument("--archives", type=Path)
    versions = p.add_mutually_exclusive_group()
    versions.add_argument("--v27", action="store_true", help="Prepare all 500 Balance windows")
    versions.add_argument("--v24", action="store_true", help="Use 0.24 controls")
    versions.add_argument("--v23", action="store_true", help="Use 0.23 windows")
    versions.add_argument("--v22", action="store_true", help="Use 0.22 windows")
    versions.add_argument("--v19", action="store_true", help="Use the separate 0.19 windows")
    versions.add_argument(
        "--v18", action="store_true", help="Use the separate 0.18 control windows"
    )
    p.add_argument("--prior", nargs="+", type=Path)
    p.add_argument("--output", type=Path)
    versions.add_argument("--v20", action="store_true", help="Use the 0.20 control windows")
    versions.add_argument(
        "--v21", action="store_true", help="Prepare the Arc control and cutoff windows"
    )
    args = p.parse_args()
    if not args.archives and not args.prior or args.prior and not args.output:
        p.error("Use --archives or supply both --prior and --output")
    cv2.setNumThreads(1)
    if args.v27:
        if args.prior:
            p.error("--v27 supports archive preparation only")
        from .balance_report import PLANS

        records = [
            r for g, plan in PLANS.items() if g != "holdout" for r in rows(ROOT.parent / plan)
        ]
        prepare(args.archives, args.windows, windows=records)
    elif args.v24:
        if args.prior:
            p.error("Use arc_screen --v24")
        ROOT = ROOT.parent / "v24"
    elif args.v23:
        if args.prior:
            p.error("Use arc_screen --v23")
        ROOT = ROOT.parent / "v23"
    elif args.v22:
        if args.prior:
            p.error("Use arc_screen --v22")
        ROOT = ROOT.parent / "v22"
    elif args.v21:
        if args.prior:
            p.error("Use arc_screen with the v21 windows")
        ROOT = ROOT.parent / "v21"
    elif args.v20:
        ROOT = ROOT.parent / "v20"
    elif args.v19:
        ROOT = ROOT.parent / "v19"
    elif args.v18:
        ROOT = ROOT.parent / "v18"
    if args.archives and not args.v27:
        prepare(args.archives, args.windows)
    if args.prior:
        nearest(args.windows, args.prior, args.output)
