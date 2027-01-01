"""Replay unseen views, rear clips and prior development clips without changing the guard online."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import cv2
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.evaluation import match
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.vision import Detection

from .pair_report import rows
from .small_eval import overlap

ROOT = Path(__file__).parent / "v15"


def camera(folder, det, depth, policy, first=1, *, observe=None):
    hd = folder.suffix == ".mp4"
    fps, n = (15, 480) if hd else (25, 125)
    truth = defaultdict(dict)
    if hd:
        labels = folder.with_name("gt" + folder.stem[1:] + ".txt")
        for line in labels.read_text().splitlines():
            k, i, *box = line.split()
            if int(k) <= n:
                truth[int(k)][int(i)] = tuple(float(v) / 3 for v in box[:4])
    else:
        labels = folder / "annotations.csv"
        for r in rows(labels):
            if r["class"] == "vehicle":
                truth[int(Path(r["filename"]).stem[3:])][int(r["target_id"])] = tuple(
                    float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")
                )
    digest = hashlib.sha256(labels.read_bytes())
    cap = cv2.VideoCapture(str(folder)) if hd else None
    session = MetricSession(fps, det, depth, **policy)
    last = {}
    try:
        for k in range(first, first + n):
            if hd:
                ok, im = cap.read()
                if not ok or im.shape[:2] != (2160, 3840):
                    raise ValueError(folder)
                im = cv2.resize(im, (1280, 720))
                digest.update(im)
            else:
                path = folder / f"img{k:05d}.jpg"
                digest.update(path.read_bytes())
                im = cv2.imread(str(path))
                if im.shape[:2] != (540, 960):
                    raise ValueError(path)
            report = session.step(im, (k - first) / fps)[0]
            tracks = report["image_tracks"]
            h, w = im.shape[:2]
            detections = [
                Detection("car", 1.0, tuple(v * scale for v, scale in zip(r["box"], (w, h, w, h))))
                for r in tracks
            ]
            gt = truth[k]
            ids = {i: tracks[j]["id"] for j, i in match(detections, gt).items()}
            visible = set(ids)
            same = {i for i in ids if last.get(i) == (k - 1, ids[i])}
            pairs = [
                {i, j}
                for i, j in combinations(gt, 2)
                if overlap(gt[i], [gt[j]]) or overlap(gt[j], [gt[i]])
            ]
            if observe is not None:
                observe(k, gt, ids, pairs)
            switches = sum(
                i in last and k - last[i][0] <= 0.5 * fps and last[i][1] != v
                for i, v in ids.items()
            )
            last.update({i: (k, v) for i, v in ids.items()})
            yield {
                "scene": folder.name,
                "frame": k,
                "truth": len(gt),
                "matched": len(ids),
                "pairs": len(pairs),
                "both": sum(p <= visible for p in pairs),
                "stable": sum(p <= same for p in pairs),
                "switches": switches,
                "alarms": sum(a["kind"] == COLLISION for a in report["alerts"]),
                "sha256": digest.hexdigest() if k == first + n - 1 else "",
            }
    finally:
        session.close()
        if cap is not None:
            cap.release()


def incident(root, row, det, depth, policy, group):
    p = root / row["name"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(p)
    cap = cv2.VideoCapture(str(p))
    session = MetricSession(cap.get(5), det, depth, **policy)
    verified = []
    alarms = []
    candidates = []
    n = 0
    anchor = None
    boxes = {}
    start = float(row.get("start") or 0)
    end = float(row.get("end") or 0)
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            ts = cap.get(0) / 1000
            if group == "openings" and ts >= 3 or group == "holdout" and ts > end + 0.5:
                break
            if group == "holdout" and im.shape[1] > 1280:
                im = cv2.resize(im, (1280, round(im.shape[0] * 1280 / im.shape[1])))
            report = session.step(im, ts)[0]
            if candidate := report.get("junction_candidate"):
                candidates.append([ts, candidate["image_ids"]])
            if row.get("ax") and n == int(row["frame"]):
                anchor = ts
                boxes = {r["id"]: r["box"] for r in report["image_tracks"]}
            for a in report["alerts"]:
                if a["kind"] == COLLISION:
                    if a.get("alert_grade") == "verified":
                        verified.append(ts)
                    alarms.append(
                        [
                            ts,
                            a["evidence"],
                            list(a.get("image_ids", ())),
                            list(a.get("bridged_ids", ())),
                        ]
                    )
            n += 1
        if (
            not n
            or row.get("ax")
            and anchor is None
            or group in ("normal", "rear")
            and abs(n - cap.get(7)) > 2
        ):
            raise ValueError(p)
        return {
            "name": p.name,
            "frames": n,
            "start": start,
            "end": end,
            "anchor": anchor,
            "boxes": json.dumps(boxes),
            **(
                {"verified": json.dumps(verified)}
                if policy.get("anticipate") or policy.get("arc") or policy.get("foresight")
                else {}
            ),
            "alarms": json.dumps(alarms),
            **({"candidates": json.dumps(candidates)} if policy.get("junction") else {}),
        }
    finally:
        session.close()
        cap.release()


def jobs(group, folder):
    if group == "hd":
        return [folder / f"c{i}.mp4" for i in range(1, 5)]
    if group in ("ua", "fresh"):
        return sorted(folder.glob("detrac_*"))
    if group == "rear":
        return [r for r in rows(ROOT / "rear.csv") if r["group"] == "marked"]
    if group == "normal":
        return [r for r in rows(ROOT.parent / "v13/round_plan.csv") if r["group"] == "A"]
    marks = {r["name"]: r for r in rows(ROOT.parent / "v14/anchors.csv")}
    return [{**r, **marks.get(r["name"], {})} for r in rows(ROOT.parent / f"v14/{group}.csv")]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["hd", "ua", "fresh", "rear", "holdout", "openings", "normal"])
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--version",
        choices=[
            "v14",
            "v15",
            "v16",
            "v17",
            "v18",
            "v19",
            "v20",
            "v21",
            "v22",
            "v23",
            "v24",
            "v25",
            "sensitive",
        ],
        required=True,
    )
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.index < a.count:
        p.error("Invalid shard")
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    policy = (
        {"advance": True, "roundabout": True}
        if a.version == "sensitive"
        else {
            {
                "v14": "recovery",
                "v15": "temporal",
                "v16": "advance",
                "v17": "selective",
                "v18": "junction",
                "v19": "anticipate",
                "v20": "converge",
                "v21": "arc",
                "v22": "consensus",
                "v23": "sustained",
                "v24": "persistence",
                "v25": "foresight",
            }[a.version]: True
        }
    )
    work = jobs(a.group, a.folder)[a.index :: a.count]
    if not work:
        raise ValueError("No inputs")
    with a.output.open("w") as f:
        writer = None
        for i, item in enumerate(work):
            data = (
                camera(item, det, depth, policy, 376 if a.group == "fresh" else 1)
                if isinstance(item, Path)
                else [incident(a.folder, item, det, depth, policy, a.group)]
            )
            for row in data:
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(i, item.name if isinstance(item, Path) else item["name"], flush=True)
