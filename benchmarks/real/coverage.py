"""Disjoint calibration, original holdout, and transfers with causal proxy feedback."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from opensight.evaluation import match
from opensight.pipeline import PIPELINE_ID
from opensight.traffic import RoadPlane, TrafficSession
from opensight.vision import Detection

from benchmarks.detrac import annotations

SIZE = (960, 540)
GAMMA = 0.02


def measure(folder, start, end, plane, bank=None, exclude=()):
    gt = annotations(folder)
    session = TrafficSession(plane, bank, gamma=GAMMA if bank else None)
    start_q = session.q
    fixed = TrafficSession(plane, bank).q if bank else None
    errors = {}
    rows = []
    ids = {}
    switches = matched = total = 0
    with (folder / (PIPELINE_ID + ".jsonl")).open() as stream:
        for i, line in enumerate(stream, 1):
            if i < start:
                continue
            if i > end:
                break
            proposals = [Detection(**d) for d in json.loads(line)]
            boxes = plane.regions(proposals, SIZE)
            frame, live, mature, _ = session.advance(boxes, SIZE)
            labels = match(boxes, gt[i])
            matched += len(labels)
            total += len(gt[i])
            for state, tube in zip(frame.tracks, frame.tubes):
                k = state[0]
                if k not in live or live[k] not in labels:
                    continue
                truth = labels[live[k]]
                switches += int(truth in ids and ids[truth] != k)
                ids[truth] = k
                if truth in errors or truth in exclude or k not in mature or i + 50 > end:
                    continue
                future = [gt[i + j].get(truth) for j in range(1, 51)]
                if None in future:
                    continue
                target = np.array([plane.project(t, SIZE) for t in future])
                distance = np.linalg.norm(target - np.array([p[:2] for p in tube]), axis=1)
                errors[truth] = distance.tolist()
                if bank:
                    radii = np.array([p[2] for p in tube])
                    score = max(distance / (1 + (np.arange(1, 51) / 25) ** 2))
                    rows.append(
                        {
                            "scene": folder.name,
                            "frame": i,
                            "truth": truth,
                            "track": k,
                            "ade": round(distance.mean(), 5),
                            "fde": round(distance[-1], 5),
                            "score": round(score, 6),
                            "fixed_q": round(fixed, 6),
                            "q": round(radii[-1] / 5, 6),
                            "fixed": int(score <= fixed),
                            "tolerance": int(score <= start_q),
                            "covered": int(np.all(distance <= radii)),
                        }
                    )
    if i < end:
        raise ValueError(folder)
    print(
        folder.name,
        start,
        end,
        "GT boxes",
        total,
        "matches",
        matched,
        "switches",
        switches,
        "eligible",
        len(errors),
        "updates",
        session.feedback_count,
    )
    if rows:
        print(
            "static, ACI, ADE, FDE, mean q, min/max q",
            *[
                np.mean([r[k] for r in rows]).round(5)
                for k in ["fixed", "covered", "ade", "fde", "q"]
            ],
            min(r["q"] for r in rows),
            max(r["q"] for r in rows),
        )
    return errors, rows


def main(root, dest):
    scene = lambda i: next(d for d in root.glob(f"detrac_{i}_*") if d.is_dir())
    plane = RoadPlane(25, sample=True)
    banned = set().union(*(v for k, v in annotations(scene(31)).items() if k <= 200))
    cal, _ = measure(scene(31), 201, 1450, plane, exclude=banned)
    bank = list(cal.values())
    config = {
        "camera": "MVI_40191",
        "fps": 25,
        "steps": 50,
        "detector": PIPELINE_ID,
        "encoder": None,
        "version": 2,
        "alpha": 0.05,
    }
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "lk5.json").write_text(
        json.dumps(
            {
                "config": config,
                "source": "UA-DETRAC MVI_40191 frames 201-1450",
                "ids": list(cal),
                "errors": bank,
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    _, rows = measure(scene(31), 1601, 2495, plane, bank, banned | set(cal))
    rows += measure(scene(32), 1, 2195, plane, bank)[1]
    image = RoadPlane(25)
    pool = []
    for j, end in [(33, 925), (35, 1950), (36, 1690)]:
        pool.extend(measure(scene(j), 1, end, image)[0].values())
    for j, end in [(34, 1225), (37, 1790)]:
        rows += measure(scene(j), 1, end, image, pool)[1]
    with (dest / "paths.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    main(a.root, a.dest)
