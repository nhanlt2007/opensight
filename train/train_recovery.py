"""Fit the 0.14 fixed-camera recovery ranker without any 0.14 evaluation files."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.participants import rank
from opensight.recovery import Paths, local_rows
from sklearn.ensemble import HistGradientBoostingClassifier

from benchmarks.real.pair_report import rows

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/real/v13"


def plan():
    for file in ("round_plan", "check"):
        for item in rows(ROOT / (file + ".csv")):
            if item["group"] in ("A", "C", "learn") and item.get("rear") != "1":
                yield item


def extract(media, cache):
    from opensight.bev_3d import MetricDepth
    from opensight.metric import MetricSession
    from opensight.realtime import WorldDetector

    cache.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    detector = WorldDetector(threads=2)
    depth = MetricDepth()
    for row in plan():
        normal = row["group"] == "A"
        path = media / ("normal" if normal else "round") / row["name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(path)
        cap = cv2.VideoCapture(str(path))
        session = MetricSession(cap.get(5), detector, depth, circulation=False)
        frames = []
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                ts = cap.get(0) / 1000
                if not normal:
                    if ts > float(row["end"]) + 0.5:
                        break
                    if image.shape[1] > 1280:
                        image = cv2.resize(
                            image, (1280, round(image.shape[0] * 1280 / image.shape[1]))
                        )
                report = session.step(image, ts)[0]
                if "approaches" in report:
                    frames.append(
                        [
                            ts,
                            {
                                k: report[k]
                                for k in (
                                    "image_tracks",
                                    "image_pairs",
                                    "approaches",
                                    "camera_shift",
                                    "background_activity",
                                )
                            },
                        ]
                    )
        finally:
            session.close()
            cap.release()
        if not frames:
            raise ValueError(path)
        (cache / (path.stem + ".json")).write_text(json.dumps(frames, separators=(",", ":")))


def zone(k):
    return (
        0.18 if "left" in k else 0.82 if "right" in k else 0.5,
        0.18 if "upper" in k else 0.82 if "lower" in k else 0.5,
    )


def examples(cache, annotation, local):
    points = {
        Path(a["video"]).name: [
            zone(i["anomaly_location_frame"])
            for i in ast.literal_eval(a["conversations"][-1]["value"])
        ]
        for a in json.loads(annotation.read_text())
    }
    for row in plan():
        name = row["name"]
        normal = row["group"] == "A"
        start, end = float(row["start"] or 0), float(row["end"] or 0)
        paths = Paths()
        frames = json.loads((cache / (Path(name).stem + ".json")).read_text())
        for ts, d in frames:
            pairs = paths.step(ts, d)
            for pair, x in local_rows(ts, d, paths.frames) if local else pairs:
                hit = not normal and start - 1.5 <= ts <= end
                px, py = pair["point"]
                near = any(np.hypot(px - a, py - b) < 0.25 for a, b in points.get(name, []))
                weight = (
                    (1.8 if ts < start else 1.0) * (1.0 if near else 0.09)
                    if hit
                    else (1.0 if normal else 2.2)
                )
                yield x, hit, weight


def export(model):
    trees = []
    for (predictor,) in model._predictors:
        nodes = []
        for n in predictor.nodes:
            leaf = bool(n["is_leaf"])
            nodes.append(
                [
                    int(n["feature_idx"]),
                    float(n["num_threshold"]),
                    -1 if leaf else int(n["left"]),
                    -1 if leaf else int(n["right"]),
                    float(n["value"]),
                ]
            )
        trees.append(nodes)
    return {"bias": float(model._baseline_prediction[0, 0]), "trees": trees}


def train(cache, annotation, local):
    x, y, w = map(np.array, zip(*examples(cache, annotation, local)))
    w[y] *= w[~y].sum() / w[y].sum()

    def fit(it, leaves, size):
        return HistGradientBoostingClassifier(
            max_iter=it,
            max_leaf_nodes=leaves,
            min_samples_leaf=size,
            l2_regularization=2.0,
            learning_rate=0.1,
            random_state=1414,
            early_stopping=False,
        ).fit(x, y, sample_weight=w)

    initial = fit(230, 22, 16)
    hard = ~y & (initial.decision_function(x) > 0.35)
    w[hard] *= 5
    model = fit(225, 20, 17)
    result = export(model)
    np.testing.assert_allclose(model.decision_function(x), [rank(result, v) for v in x], atol=1e-8)
    print(
        "files",
        len(list(plan())),
        "pairs",
        len(x),
        "event labels",
        y.sum(),
        "hard negatives",
        hard.sum(),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "annotation", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--extract", type=Path)
    a = p.parse_args()
    if a.extract:
        extract(a.extract, a.cache)
    a.output.write_text(
        json.dumps([train(a.cache, a.annotation, k) for k in (False, True)], separators=(",", ":"))
        + "\n"
    )
