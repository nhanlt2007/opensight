"""Train a pre-onset image-pair ranker. Input files are listed in versioned manifests."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.advance import eligible
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.reader import FileReader
from opensight.realtime import WorldDetector
from opensight.recovery import Paths

from benchmarks.real.pair_report import rows

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "real"


def plan():
    clips = rows(ROOT / "v13/round_plan.csv") + rows(ROOT / "v13/check.csv")
    return sorted(
        [r for r in clips if r["group"] in ("A", "C")] + rows(ROOT / "v14/openings.csv"),
        key=lambda r: r["name"],
    )


def extract(path, item, det, depth):
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    event = item["group"] == "C"
    stop = float(item["start"]) if event else float("inf") if item["group"] == "A" else 3.0
    cap = cv2.VideoCapture(str(path))
    reader = FileReader(cap, width=1280 if event else 0)
    s = MetricSession(cap.get(5), det, depth, temporal=True)
    features = []
    history = Paths()
    try:
        while True:
            t, im = reader.read()
            if im is None or t >= stop:
                break
            r = s.step(im, t)[0]
            if "circulating" not in r:
                continue
            if not s.conflict.zoom.history or r["camera_shift"] > 0.22:
                history = Paths()
            for _, v in history.step(t, r):
                if eligible(v):
                    features.append([int(event), int(event and t >= stop - 1.5), *v])
        if im is None and stop != float("inf") and cap.get(0) / 1000 + 0.2 < stop:
            raise ValueError(path)
    finally:
        reader.close()
        s.close()
        cap.release()
    return features


def fit(cache, out, selective=False):
    from sklearn.ensemble import HistGradientBoostingClassifier

    samples = [
        row for r in plan() for row in json.loads((cache / (r["sha256"] + ".json")).read_text())
    ]
    a = np.array(samples)
    y = a[:, 1].astype(bool)
    # Exclude absolute image location, camera shift, activity and scene density.
    cols = [i for i in range(55) if not 36 <= i <= 40]
    X = a[:, 2:][:, cols]
    w = np.where(a[:, 0] == 1, 0.28, 1.0)
    if selective:
        # Give complete negative clips more influence than pre-event context.
        w[a[:, 0] == 0] *= 2
    w[y] = w[~y].sum() / y.sum()
    model = HistGradientBoostingClassifier(
        max_iter=700 if selective else 300,
        max_leaf_nodes=37 if selective else 25,
        min_samples_leaf=12,
        l2_regularization=2.0,
        learning_rate=0.085,
        random_state=1616,
        early_stopping=False,
    )
    model.fit(X, y, sample_weight=w)
    trees = []
    for (pred,) in model._predictors:
        trees.append(
            [
                [
                    cols[int(v["feature_idx"])],
                    float(v["num_threshold"]),
                    -1 if v["is_leaf"] else int(v["left"]),
                    int(v["right"]),
                    float(v["value"]),
                ]
                for v in pred.nodes
            ]
        )
    result = {"bias": float(model._baseline_prediction.item()), "trees": trees}
    from opensight.participants import rank

    np.testing.assert_allclose(
        [rank(result, v) for v in a[:, 2:]], model.decision_function(X), atol=1e-10
    )
    out.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(
        "clips, rows, weak positives, trees, SHA256",
        len(plan()),
        len(y),
        int(y.sum()),
        len(trees),
        hashlib.sha256(out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--media", type=Path, help="Folder of MP4 files for extraction")
    p.add_argument("--output", type=Path, help="Fit from extracted features and export model JSON")
    p.add_argument("--selective", action="store_true", help="Fit the 0.17 ranker")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.index < a.count or not (a.media or a.output) or (a.output and a.count != 1):
        p.error("Invalid stage or shard")
    if a.media:
        cv2.setNumThreads(1)
        det = WorldDetector(threads=2)
        depth = MetricDepth()
        a.cache.mkdir(exist_ok=True, parents=True)
        for r in plan()[a.index :: a.count]:
            target = a.cache / (r["sha256"] + ".json")
            features = extract(a.media / r["name"], r, det, depth)
            target.write_text(json.dumps(features))
            print(r["name"], len(features), flush=True)
    if a.output:
        fit(a.cache, a.output, a.selective)
