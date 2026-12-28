"""Rebuild a camera-specific profile and compare track identity on annotated UA-DETRAC frames."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from opensight.evaluation import match
from opensight.traffic import RoadPlane, TrafficSession
from opensight.vision import Detection, Proposals


def cache(folder):
    from PIL import Image

    detector = Proposals()
    path = folder / "mobile.jsonl"
    with path.with_suffix(".tmp").open("w") as out:
        for i, image in enumerate(sorted(folder.glob("image*.jpg")), 1):
            if i > (2495 if "40191" in folder.name else 180):
                break
            if image.name != f"image{i:06}.jpg":
                raise ValueError("Missing input frames")
            with Image.open(image) as im:
                print(json.dumps([vars(b) for b in detector(im)]), file=out)
    out_path = path.with_suffix(".tmp")
    out_path.replace(path)


def annotations(folder):
    rows = defaultdict(dict)
    with (folder / "annotations.csv").open() as f:
        for r in csv.DictReader(f):
            if r["class"] == "vehicle":
                rows[int(r["filename"][5:11])][int(r["target_id"])] = tuple(
                    float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")
                )
    return rows


def run(folder, start, end, encoder=None, exclude=()):
    from PIL import Image

    plane = RoadPlane(25, sample="40191" in folder.name)
    gt = annotations(folder)
    session = TrafficSession(plane)
    last = {}
    changes = matches = 0
    errors = {}
    frame = 0
    with (folder / "mobile.jsonl").open() as f:
        for frame, line in enumerate(f, 1):
            if frame < start:
                continue
            if frame > end:
                break
            size = (960, 540)
            boxes = plane.regions([Detection(**d) for d in json.loads(line)], size)
            emb = None
            if encoder:
                with Image.open(folder / f"image{frame:06}.jpg") as rgb:
                    emb = encoder(rgb, boxes)
            result, live, valid, _ = session.advance(boxes, size, emb)
            labels = match(boxes, gt[frame])
            for state, tube in zip(result.tracks, result.tubes):
                tid = state[0]
                if tid not in live or live[tid] not in labels:
                    continue
                truth = labels[live[tid]]
                matches += 1
                changes += int(truth in last and last[truth] != tid)
                last[truth] = tid
                if tid not in valid or truth in errors or truth in exclude or frame + 50 > end:
                    continue
                if not all(truth in gt[frame + j] for j in range(1, 51)):
                    continue
                target = np.array([plane.project(gt[frame + j][truth], size) for j in range(1, 51)])
                predicted = np.array([t[:2] for t in tube])
                errors[truth] = np.linalg.norm(target - predicted, axis=1).round(5).tolist()
    if frame < end:
        raise ValueError(f"Missing detections for {end - frame} frames")
    print(
        folder.name,
        start,
        end,
        "SSL" if encoder else "motion",
        "matched",
        matches,
        "ID changes",
        changes,
        "paths",
        len(errors),
    )
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--profile", type=Path, default=Path("mvi40191.json"))
    parser.add_argument("--detect", action="store_true")
    args = parser.parse_args()
    folder = next(args.root.glob("detrac_31_*"))
    if args.detect:
        cache(folder)
    split = annotations(folder)
    banned = set().union(*(split[i] for i in range(1, 201)))
    cal = run(folder, 201, 1450, exclude=banned)
    plane = RoadPlane(25, sample=True)
    q = TrafficSession(plane, list(cal.values())).q
    config = {
        "camera": "MVI_40191",
        "fps": 25,
        "steps": 50,
        "detector": "mobilenet-fpn-035",
        "encoder": None,
        "version": 2,
        "alpha": 0.05,
    }
    args.profile.write_text(
        json.dumps(
            {
                "config": config,
                "source": "UA-DETRAC MVI_40191 frames 201-1450, original JPEGs",
                "ids": list(cal),
                "errors": list(cal.values()),
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    print("calibration q", q, "final radius", q * 5)
    held = run(folder, 1601, 2495, exclude=banned | set(cal))
    radii = q * (1 + (np.arange(1, 51) / 25) ** 2)
    scores = np.asarray(list(held.values()))
    print(
        "whole paths covered",
        int(np.all(scores <= radii, axis=1).sum()),
        "/",
        len(scores),
        "ADE",
        scores.mean(),
        "FDE",
        scores[:, -1].mean(),
    )
    if args.encoder:
        from opensight.encoder import Appearance

        enc = Appearance(args.encoder)
        for seq in [1, 31, 57]:
            scene = next(args.root.glob(f"detrac_{seq}_*"))
            if args.detect and seq != 31:
                cache(scene)
            for model in [None, enc]:
                run(scene, 1, 180, model)


if __name__ == "__main__":
    main()
