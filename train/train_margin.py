"""Refit a motion forest with false positives from older traffic controls."""

import argparse
import json
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.realtime import WorldDetector

from .train_arc import ROOT, controls, extract, fit, rows, sources


def training_inputs():
    items = sources() + [r for r in rows(ROOT / "v20/carmel.csv") if r["label"] == "0"]
    excluded = rows(ROOT / "v14/holdout.csv") + [
        r for version in range(21, 25) for r in rows(ROOT / f"v{version}/carmel.csv")
    ]
    hashes = {r["sha256"] for r in items}
    if (
        len(items) != 490
        or len(hashes) != len(items)
        or not hashes.isdisjoint(r["sha256"] for r in excluded)
    ):
        raise ValueError("Training manifest size or split changed")
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--ota", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if bool(a.videos) != bool(a.ota):
        parser.error("Supply --videos and --ota together")
    records = training_inputs()
    if a.videos:
        a.cache.mkdir(parents=True, exist_ok=True)
        cv2.setNumThreads(1)
        det = WorldDetector(threads=2)
        depth = MetricDepth()
        for r in records:
            values = (
                controls(a.ota, r, det, depth)
                if "shard" in r
                else extract(a.videos / r["name"], r, det, depth)
            )
            (a.cache / (r["sha256"] + ".json")).write_text(json.dumps(values, allow_nan=False))
    fit(a.cache, a.output, items=records, mine=True)
