"""Replay additional TAD files after freezing both policies. File labels only."""

import argparse
import csv
import hashlib
import random
import zipfile
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .advance_eval import evaluate
from .pair_report import rows

ROOT = Path(__file__).parent / "v21"


def prepare(archive, folder, manifest, *, v22=False, v24=False):
    seen = {r["path"] for g in ("v16", "v17") for r in rows(ROOT.parent / g / "screen.csv")}
    seen.update(r["path"] for r in rows(ROOT.parent / "v20/additional.csv"))
    if v24:
        seen.update(r["path"] for r in rows(ROOT.parent / "v22/additional.csv"))
    if v22 or v24:
        seen.update(r["path"] for r in rows(ROOT / "additional.csv"))
    folder.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(archive) as source, manifest.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", "path", "sha256", "frames", "fps", "width", "height"])
        pool = sorted(
            p
            for p in source.namelist()
            if p.endswith(".mp4") and "/train/accident" in p and p not in seen
        )
        if len(pool) != (77 if v24 else 101 if v22 else 117):
            raise ValueError("Unexpected TAD archive")
        for path in random.Random(2424 if v24 else 2222 if v22 else 2121).sample(
            pool, 24 if v22 or v24 else 16
        ):
            target = folder / Path(path).name
            raw = source.read(path)
            if target.exists() and target.read_bytes() != raw:
                raise ValueError(target)
            target.write_bytes(raw)
            cap = cv2.VideoCapture(str(target))
            try:
                if not cap.isOpened() or cap.get(7) <= 0:
                    raise ValueError(target)
                writer.writerow(
                    [
                        target.name,
                        path,
                        hashlib.sha256(raw).hexdigest(),
                        int(cap.get(7)),
                        cap.get(5),
                        int(cap.get(3)),
                        int(cap.get(4)),
                    ]
                )
            finally:
                cap.release()


def run(folder, manifest, out, index, count, *, v22=False, v24=False):
    policies = (
        [("sustained", "v23"), ("persistence", "v24")]
        if v24
        else [("arc", "v21"), ("consensus", "v22")]
        if v22
        else [("converge", "v20"), ("arc", "v21")]
    )
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    with out.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=["name", "version", "frames", "events"], lineterminator="\n"
        )
        w.writeheader()
        for item in rows(manifest)[index::count]:
            for policy, version in policies:
                record = evaluate(folder / item["name"], item, det, depth, {policy: True})
                w.writerow(
                    {"version": version, **{k: record[k] for k in ("name", "frames", "events")}}
                )
                f.flush()
                print(item["name"], version, record["frames"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--prepare", type=Path, help="Extract a manifest from the TAD archive in place of inference"
    )
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    versions = p.add_mutually_exclusive_group()
    versions.add_argument("--v24", action="store_true")
    versions.add_argument("--v22", action="store_true")
    args = p.parse_args()
    if not 0 <= args.index < args.count:
        p.error("invalid shard")
    if args.prepare:
        prepare(args.prepare, args.folder, args.output, v22=args.v22, v24=args.v24)
    else:
        run(
            args.folder,
            (ROOT.parent / "v24" if args.v24 else ROOT.parent / "v22" if args.v22 else ROOT)
            / "additional.csv",
            args.output,
            args.index,
            args.count,
            v22=args.v22,
            v24=args.v24,
        )
