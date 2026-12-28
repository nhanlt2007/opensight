"""Recompute detections from every frame. No tracker state cached."""

import argparse
import json
from pathlib import Path

import cv2
from opensight.pipeline import PIPELINE_ID as MODEL_ID
from opensight.pipeline import Keyframes
from opensight.realtime import CpuDetector

from .accident_data import selection


def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(path)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            yield bgr
    finally:
        cap.release()


def save(dest, stream, model):
    temp = dest.with_suffix(".tmp")
    with temp.open("w") as out:
        count = 0
        pipeline = Keyframes(model)
        for image in stream:
            print(json.dumps([vars(b) for b in pipeline(image)]), file=out)
            count += 1
        if not count:
            raise ValueError(dest)
    temp.replace(dest)
    print(dest.name, count, flush=True)


def road(root, model):
    for i in range(31, 38):
        scene = next(d for d in root.glob(f"detrac_{i}_*") if d.is_dir())

        def images(folder):
            for j, path in enumerate(sorted(folder.glob("image*.jpg")), 1):
                if path.name != f"image{j:06}.jpg":
                    raise ValueError(path)
                yield cv2.imread(str(path))

        save(scene / (MODEL_ID + ".jsonl"), images(scene), model)


def cctv(root, model):
    for row in selection(root):
        src = root / Path(row["path"]).name
        save(src.with_suffix("." + MODEL_ID + ".jsonl"), frames(src), model)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", choices=["road", "cctv"])
    a = p.parse_args()
    (road if a.data == "road" else cctv)(a.root, CpuDetector())
