"""Fit a camera context model from previous recordings and development views."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
from opensight.circulation import descriptor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/real"


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def examples(data):
    for version in ["v12", "v12/check", "v13"]:
        for r in rows(ROOT / version / ("round_plan.csv" if version == "v13" else "manifest.csv")):
            if version == "v13" and not int(r["dev"]):
                continue
            folder = (
                version + "/unseen"
                if version != "v13"
                else ("v5/normal" if r["group"] == "A" else "v13/round")
            )
            path = data / folder / r["name"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError(path)
            cap = cv2.VideoCapture(str(path))
            ok, im = cap.read()
            cap.release()
            if not ok:
                raise ValueError(path)
            if folder == "v13/round" and im.shape[1] > 1280:
                im = cv2.resize(im, (1280, round(1280 * im.shape[0] / im.shape[1])))
            for image in (im, cv2.flip(im, 1)):
                yield path.name, version == "v13", descriptor(image)


def fit(data, output):
    names, y, x = map(np.array, zip(*examples(data)))
    print(len(names), sum(y), flush=True)
    norm = StandardScaler().fit(x)
    xx = norm.transform(x)
    model = SVC(C=4, class_weight="balanced").fit(xx, y)
    np.savez_compressed(
        output,
        mean=norm.mean_.astype("f"),
        scale=norm.scale_.astype("f"),
        support=model.support_vectors_.astype("f"),
        coef=model.dual_coef_[0],
        gamma=model._gamma,
        bias=model.intercept_[0],
    )
    from opensight.circulation import Scene

    scene = Scene(output)
    np.testing.assert_allclose([scene.score(v) for v in x], model.decision_function(xx), atol=2e-5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    cv2.setNumThreads(1)
    a = p.parse_args()
    fit(a.data, a.output)
