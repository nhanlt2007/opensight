"""Replay marked impacts and trace the first broken link in participant attribution."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .accident_data import selection
from .pair_report import ROOT, match, rows


def audit(
    path,
    detector,
    depth,
    label,
    anchor,
    prior,
    *,
    release=False,
    joint=False,
    view_aware=False,
    trace=False,
):
    cap = cv2.VideoCapture(str(path))
    session = MetricSession(
        cap.get(5),
        detector,
        depth,
        legacy_pairs=not release,
        joint=joint,
        bridge=False,
        view_aware=view_aware,
    )
    window = []
    boxes = {}
    try:
        for i in range(int(label["accident_frame"])):
            ok, image = cap.read()
            if not ok:
                raise ValueError(path)
            ts = cap.get(0) / 1000
            frame = session.step(image, ts)[0]
            if i == int(anchor["frame"]):
                boxes = {t["id"]: t["box"] for t in frame["image_tracks"]}
            if 0 < float(prior["impact_s"]) - ts <= 1.5:
                window.append(frame)
    finally:
        session.close()
        cap.release()
    x, y, u, v = [float(label[k]) for k in ("x1", "y1", "x2", "y2")]

    def inside(p):
        i, j = p["point"]
        return x <= i <= u and y <= j <= v

    options = [p for frame in window for p in frame["image_pairs"]]
    localized = [p for p in options if inside(p)]
    alarms = [p for frame in window for p in frame["alerts"] if p.get("source") == "image_pair"]
    if (
        len(options) != int(prior["proposal_window"])
        or len(alarms) != int(prior["pair_window"])
        or bool(localized) != bool(int(prior["proposal_hit"]))
        or any(map(inside, alarms)) != bool(int(prior["pair_hit"]))
    ):
        raise ValueError("Replay drift: " + path.stem)
    points = [p for f in window for p in f["motion_peaks"] if inside(p)]
    reason = (
        "hit"
        if int(prior["guarded_hit"])
        else "no_proposal"
        if not options
        else "outside"
        if not localized
        else "unconfirmed"
    )
    links = ""
    anchor_ids = ""
    if anchor["ax"]:
        from itertools import combinations

        possible = [pair for pair in combinations(boxes, 2) if match(boxes, pair, anchor)]
        anchor_ids = "|".join(f"{i} {j}" for i, j in possible)
        links = (
            "no_two_boxes"
            if not possible
            else "not_proposed"
            if not int(prior["proposal_any_match"])
            else "not_confirmed"
            if not int(prior["pair_match"])
            else "paired"
        )
    evidence = {}
    if trace:
        top = max(alarms, key=lambda p: p["evidence"], default=None)
        ids = top["image_ids"] if top else ()
        if anchor["ax"] and " ".join(map(str, ids)) != prior["pair_ids"]:
            raise ValueError("Participant ID drift: " + path.stem)
        evidence = {
            "impact_region": json.dumps([x, y, u, v], separators=(",", ":")),
            "top_ids": " ".join(map(str, ids)),
            "top_x": top["point"][0] if top else "",
            "top_y": top["point"][1] if top else "",
            "top_in_region": int(inside(top)) if top else "",
            "geometry_only": int(top.get("geometry_only", False)) if top else "",
            "tracked_boxes": json.dumps(boxes, allow_nan=False, separators=(",", ":")),
        }
    return {
        **evidence,
        "clip": path.stem,
        "guarded": reason,
        "anchor": links,
        "compatible_ids": anchor_ids,
        "anchor_boxes": len(boxes),
        "window_frames": len(window),
        "max_visible": max(len(f["image_tracks"]) for f in window),
        "in_box_peaks": len(points),
        "proposals": len(options),
        "localized": len(localized),
        "alarms": len(alarms),
        "best_local_rank": max((p["evidence"] for p in localized), default=""),
    }


def main(args):
    cv2.setNumThreads(1)
    selection(args.crash)
    labels = {Path(r["path"]).stem: r for r in rows(args.crash / "metadata-real.csv")}
    root = (
        ROOT.parent / "v10/final"
        if args.release_test
        else ROOT.parent / "v10"
        if args.v10_test
        else ROOT.parent / "v09/check"
        if args.check
        else ROOT
    )
    stats = {r["clip"]: r for r in rows(args.output / "fresh.csv")}
    hashes = {Path(r["name"]).stem: r["sha256"] for r in rows(root / "manifest.csv")}
    detector = WorldDetector()
    depth = MetricDepth()
    with (args.output / "audit.csv").open("w") as f:
        for i, anchor in enumerate(rows(root / "anchors.csv")):
            name = anchor["clip"]
            path = args.new / "unseen" / (name + ".mp4")
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(path)
            item = audit(
                path,
                detector,
                depth,
                labels[name],
                anchor,
                stats[name],
                release=args.check or args.v10_test or args.release_test,
                joint=(args.v10_test or args.release_test) and not args.v09,
                view_aware=args.release_test,
                trace=args.v10_test or args.release_test,
            )
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(item), lineterminator="\n")
                writer.writeheader()
            writer.writerow(item)
            print(i + 1, name, item["guarded"], item["anchor"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("crash", "new", "output"):
        p.add_argument(key, type=Path)
    cohort = p.add_mutually_exclusive_group()
    cohort.add_argument("--check", action="store_true", help="Audit the v0.9 release set")
    cohort.add_argument("--v10-test", action="store_true")
    cohort.add_argument("--release-test", action="store_true")
    p.add_argument("--v09", action="store_true", help="Use 0.9 on the 0.10 test videos")
    args = p.parse_args()
    if args.v09 and not (args.v10_test or args.release_test):
        p.error("--v09 requires --v10-test or --release-test")
    main(args)
