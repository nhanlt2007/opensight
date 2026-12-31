"""Run frozen policies on raw video, then join annotations outside inference."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.conflict import fuse
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector

from .accident_data import selection
from .pair_report import ROOT, rows, score


def replay(
    path,
    detector,
    depth,
    row,
    control,
    anchor,
    *,
    visibility=False,
    legacy_pairs=False,
    final=False,
    protect_pairs=False,
    joint=False,
    view_aware=False,
    bridge=False,
    attribution=False,
    circulation=False,
    recovery=False,
    temporal=False,
    advance=False,
    selective=False,
    junction=False,
    anticipate=False,
    converge=False,
    arc=False,
    consensus=False,
    sustained=False,
    persistence=False,
    control_duration=6,
    observe=None,
):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path)
    fps = cap.get(5)
    total = int(cap.get(7))
    w, h = int(cap.get(3)), int(cap.get(4))
    stats = {"width": w, "height": h, "fps": fps, "declared_frames": total, "focus": 0}
    session = (
        MetricSession(
            fps,
            detector,
            depth,
            visibility_check=final,
            protect_pairs=protect_pairs,
            joint=joint,
            view_aware=view_aware,
            bridge=bridge,
            attribution=attribution,
            circulation=circulation,
            recovery=recovery,
            temporal=temporal,
            advance=advance,
            selective=selective,
            junction=junction,
            anticipate=anticipate,
            converge=converge,
            arc=arc,
            consensus=consensus,
            sustained=sustained,
            persistence=persistence,
        )
        if visibility and not legacy_pairs
        else MetricSession(fps, detector, depth, legacy_pairs=True)
    )
    events = {k: [] for k in ("v07", "guarded", "review", "pair", "proposal")}
    if final:
        events["ungated"] = []
    snapshots = {}
    n = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            ts = cap.get(0) / 1000
            if control and ts >= control_duration or row and n == int(row["accident_frame"]):
                break
            report = session.step(image, ts)[0]
            stats["focus"] += int(report["focus_pass"])
            if observe is not None:
                observe(n, ts, report)
            if anchor and n == int(anchor["frame"]):
                snapshots["proposal"] = {t["id"]: t["box"] for t in report["image_tracks"]}
                snapshots["pair"] = snapshots["proposal"]
                snapshots["v07"] = {
                    (report["generation"], t["id"]): tuple(
                        a / b for a, b in zip(t["box"], (w, h, w, h))
                    )
                    for t in report["tracks"]
                }
                stats["anchor_s"] = ts
            n += 1
            peaks = report["motion_peaks"]
            contacts = report["metric_contacts"]
            actual = [a for a in report["alerts"] if a["kind"] == COLLISION]
            if final:
                events["ungated"].extend(
                    (ts, *e["point"], e["evidence"], ())
                    for e in [*actual, *report.get("visibility_rejections", [])]
                )
            prior = fuse(peaks, contacts, "guarded")
            if not visibility and prior != [a for a in actual if a["source"] != "image_pair"]:
                raise ValueError("Legacy path drift")
            for key, items in (
                ("v07", prior),
                ("guarded", actual),
                ("review", fuse(peaks, contacts, "review")),
                ("pair", [a for a in actual if a["source"] == "image_pair"]),
                ("proposal", report["image_pairs"]),
            ):
                for a in items:
                    ids = (
                        a.get("image_ids", ())
                        if key != "v07"
                        else tuple((report["generation"], i) for i in a["ids"])
                    )
                    events[key].append((ts, *a["point"], a["evidence"], ids))
    finally:
        session.close()
        cap.release()
    if not n:
        raise ValueError(path)
    if row:
        if (
            not ok
            or n != int(row["accident_frame"])
            or abs(ts - float(row["accident_time"])) > 0.05
        ):
            raise ValueError((path, n, ts))
    elif control:
        if not ok or ts < control_duration:
            raise ValueError((path, n, ts))
    elif abs(n - total) > 2:
        raise ValueError((path, n, total))
    stats.update(frames=n, type=row["type"] if row else "", impact_s=ts if row else "")
    stats.setdefault("anchor_s", "")
    stats.update(score(events, ts, row, snapshots, anchor))
    if visibility:
        from itertools import combinations

        from .pair_report import match

        stats["compatible"] = ""
        if anchor and anchor["ax"]:
            boxes = snapshots["pair"]
            stats["compatible"] = int(
                any(match(boxes, ids, anchor) for ids in combinations(boxes, 2))
            )
        for key in list(stats):
            if key.startswith("v07_"):
                del stats[key]
    return stats


def main(args):
    cv2.setNumThreads(1)
    selection(args.crash)
    labels = {Path(r["path"]).name: r for r in rows(args.crash / "metadata-real.csv")}
    anchors = {r["clip"]: r for r in rows(ROOT / "anchors.csv")}
    detector = WorldDetector()
    depth = MetricDepth()
    args.output.mkdir(parents=True, exist_ok=True)
    for group in args.groups:
        files = [r for r in rows(ROOT / "manifest.csv") if r["group"] == group]
        folder = args.new / ("highway" if group in ("elevated", "excluded") else "unseen")
        out = args.output / (group + ".csv")
        with out.with_suffix(".part").open("w") as stream:
            for i, item in enumerate(files):
                name = item["name"]
                path = folder / name
                if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError(path)
                if group == "control" and float(labels[name]["accident_time"]) < 9:
                    raise ValueError(name)
                label = labels[name] if group == "fresh" else None
                stats = replay(
                    path, detector, depth, label, group == "control", anchors.get(path.stem)
                )
                result = dict(clip=path.stem, **stats)
                if not i:
                    writer = csv.DictWriter(stream, fieldnames=list(result), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
                stream.flush()
                print(group, i + 1, name, stats["frames"], flush=True)
        out.with_suffix(".part").replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("crash", "new", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("groups", nargs="+", choices=["fresh", "control", "elevated", "excluded"])
    main(p.parse_args())
