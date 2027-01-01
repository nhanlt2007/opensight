"""Replay SVMOT occlusions, Carmel controls or held-out TAD files."""

import argparse
import configparser
import csv
import hashlib
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
from opensight.alerts import COLLISION
from opensight.bev_3d import MetricDepth
from opensight.evaluation import match
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.vision import Detection

from .advance_eval import evaluate
from .anticipation_eval import windows
from .episodes_eval import Episodes
from .pair_report import rows
from .temporal_eval import camera

ROOT = Path(__file__).parent
VERSIONS = {"v24": "persistence", "v25": "foresight"}
SVMOT_SHA = "aae153a21a46f9fe37068ee006a65abd58894efaabc4390404eadcc08be8bd7a"


def prepare(archive, folder):
    past = [
        r
        for key in (
            "v16/screen",
            "v17/screen",
            "v16/tad",
            "v20/additional",
            "v21/additional",
            "v22/additional",
            "v24/additional",
        )
        for r in rows(ROOT / (key + ".csv"))
    ]
    used = {r["path"] for r in past}
    digests = {r["sha256"] for r in past}
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        pool = sorted(
            n
            for n in z.namelist()
            if n.endswith(".mp4") and "/train/accident" in n and n not in used
        )
        if len(pool) != 53:
            raise ValueError("Unexpected population")
        names = set()
        for name in random.Random(2525).sample(pool, 24):
            data = z.read(name)
            path = folder / Path(name).name
            digest = hashlib.sha256(data).hexdigest()
            if (
                digest in digests
                or path.name in names
                or path.exists()
                and path.read_bytes() != data
            ):
                raise ValueError(name)
            digests.add(digest)
            names.add(path.name)
            path.write_bytes(data)
            cap = cv2.VideoCapture(str(path))
            try:
                if not cap.isOpened() or cap.get(7) <= 0:
                    raise ValueError(path)
                yield {
                    "name": path.name,
                    "path": name,
                    "sha256": digest,
                    "frames": int(cap.get(7)),
                    "fps": cap.get(5),
                    "width": int(cap.get(3)),
                    "height": int(cap.get(4)),
                }
            finally:
                cap.release()


def annotations(frame):
    boxes = {}
    pairs = set()
    for obj in frame["objects"]:
        k = obj["object_id"]
        x, y, w, h = obj["bbox"]
        if k in boxes or min(w, h) <= 0:
            raise ValueError("Invalid annotations")
        boxes[k] = (x, y, x + w, y + h)
        for occlusion in obj["occlusions"]:
            j = occlusion["occluder_id"]
            if j != k and occlusion["area"] > 0:
                pairs.add(tuple(sorted((k, j))))
    return boxes, pairs


def track(z, name, detector, depth, version):
    root = "data/" + name + "/"
    conf = configparser.ConfigParser()
    conf.read_string(z.read(root + "seqinfo.ini").decode())
    s = conf["Sequence"]
    fps = s.getfloat("framerate")
    w, h = s.getint("imwidth"), s.getint("imheight")
    raw = z.read(root + "occlusion.json")
    labels = {r["frame_id"]: r for r in json.loads(raw)}
    n = s.getint("seqlength")
    digest = hashlib.sha256(raw)
    session = MetricSession(fps, detector, depth, **{VERSIONS[version]: True})
    pairs = both = stable = truth = matched = switches = missing = 0
    last = {}
    episodes = Episodes()
    events = []
    strict = []
    try:
        for k in range(1, n + 1):
            data = z.read(root + f"img/{k:04d}.jpg")
            digest.update(data)
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape[:2] != (h, w):
                raise ValueError((name, k))
            if w > 1280:
                im = cv2.resize(im, (1280, round(h * 1280 / w)))
            report = session.step(im, (k - 1) / fps)[0]
            for a in report["alerts"]:
                if a["kind"] == COLLISION:
                    events.append(k)
                    if a.get("alert_grade") == "verified":
                        strict.append(k)
            tracks = report["image_tracks"]
            dets = [
                Detection("car", 1.0, tuple(x * y for x, y in zip(t["box"], (w, h, w, h))))
                for t in tracks
            ]
            gt, overlaps = annotations(labels[k])
            ids = {i: tracks[j]["id"] for j, i in match(dets, gt).items()}
            if len(set(ids.values())) != len(ids):
                raise ValueError("Repeated track")
            truth += len(gt)
            matched += len(ids)
            same = {i for i in ids if last.get(i) == (k - 1, ids[i])}
            switches += sum(
                i in last and k - last[i][0] <= fps * 0.5 and last[i][1] != v
                for i, v in ids.items()
            )
            last.update({i: (k, v) for i, v in ids.items()})
            episodes(k, gt, ids, [p for p in overlaps if set(p) <= gt.keys()])
            for i, j in overlaps:
                if i not in gt or j not in gt:
                    missing += 1
                    continue
                pairs += 1
                both += int(i in ids and j in ids)
                stable += int(i in same and j in same)
    finally:
        session.close()
    return {
        "name": name,
        "version": version,
        "frames": n,
        "fps": fps,
        "width": w,
        "height": h,
        "truth": truth,
        "matched": matched,
        "pairs": pairs,
        "both": both,
        "stable": stable,
        "switches": switches,
        "missing": missing,
        "episodes": json.dumps(episodes.complete, separators=(",", ":")),
        "alerts": json.dumps(events),
        "verified": json.dumps(strict),
        "sha256": digest.hexdigest(),
    }


def replay(a):
    if a.group == "prepare":
        yield from prepare(a.source, a.folder)
        return
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    if a.group == "svmot":
        digest = hashlib.sha256()
        with a.source.open("rb") as src:
            for chunk in iter(lambda: src.read(4 * 1024**2), b""):
                digest.update(chunk)
        if digest.hexdigest() != SVMOT_SHA:
            raise ValueError("Archive does not match SVMOT v1.0")
        with zipfile.ZipFile(a.source) as z:
            names = sorted(
                p.split("/")[1]
                for p in z.namelist()
                if p.startswith("data/seq_") and p.endswith("/seqinfo.ini")
            )
            if len(set(names)) != 30 or len(names) != 30:
                raise ValueError("Expected 30 SVMOT sequences")
            for name in names[a.index :: a.count]:
                for v in VERSIONS:
                    yield track(z, name, detector, depth, v)
    elif a.group == "detrac":
        for row in rows(ROOT / "v20/later.csv")[a.index :: a.count]:
            for v, policy in VERSIONS.items():
                seq = Episodes()
                records = list(
                    camera(
                        a.source / row["name"], detector, depth, {policy: True}, 751, observe=seq
                    )
                )
                if records[-1]["sha256"] != row["sha256"]:
                    raise ValueError("Different sequence")
                yield {
                    "name": row["name"],
                    "version": v,
                    "sha256": row["sha256"],
                    **{
                        k: sum(r[k] for r in records)
                        for k in (
                            "truth",
                            "matched",
                            "pairs",
                            "both",
                            "stable",
                            "switches",
                            "alarms",
                        )
                    },
                    "episodes": json.dumps(seq.complete, separators=(",", ":")),
                }
    elif a.group == "tad":
        for item in rows(ROOT / "v25/additional.csv")[a.index :: a.count]:
            for v, policy in VERSIONS.items():
                rec = evaluate(a.source / item["name"], item, detector, depth, {policy: True})
                yield dict(version=v, **{k: rec[k] for k in ("name", "frames", "events")})
    else:
        for item in rows(ROOT / "v24/carmel.csv")[a.index :: a.count]:
            yield windows(a.source, item, detector, depth, {"foresight": True})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["detrac", "svmot", "prepare", "tad", "carmel"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.index < args.count or args.group == "prepare" and not args.folder:
        p.error("Invalid shard or missing --folder for TAD extraction")
    with args.output.open("w") as output:
        writer = None
        for r in replay(args):
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(r), lineterminator="\n")
                writer.writeheader()
            writer.writerow(r)
            output.flush()
            print(r["name"], r.get("version", ""), flush=True)
