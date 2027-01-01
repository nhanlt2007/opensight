"""Extract causal pair histories from real recordings and fit an onset ranker."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.recovery import Paths

from benchmarks.real.selective_eval import carmel

from .train_margin import training_inputs


def frames(path, item):
    if "shard" in item:
        for ms, im in carmel(path, item):
            yield ms / 1000, im
        return
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    stop = {"C": float(item.get("start") or 0), "A": float("inf"), "opening": 3}[item["group"]]
    n = 0
    last = 0.0
    try:
        while True:
            ok, im = cap.read()
            t = cap.get(0) / 1000
            if not ok:
                if (
                    not n
                    or (stop == float("inf") and abs(n - cap.get(7)) > 2)
                    or (stop != float("inf") and last + 0.2 < stop)
                ):
                    raise ValueError(path)
                break
            if t >= stop:
                break
            if item["group"] == "C" and im.shape[1] > 1280:
                im = cv2.resize(im, (1280, round(im.shape[0] * 1280 / im.shape[1])))
            yield t, im
            last = t
            n += 1
    finally:
        cap.release()


def extract(path, item, detector, depth):
    fps = 10
    if "shard" not in item:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(5)
        cap.release()
    session = MetricSession(fps, detector, depth, foresight=True)
    samples = []
    paths = Paths()
    active = None

    def capture(t, d, alerts, threshold, reset=False):
        nonlocal paths, active
        now = d["circulating"] and d["circulation_margin"] >= 0.55
        if reset or d["camera_shift"] > 0.22 or now != active:
            paths = Paths()
        active = now
        if d["camera_shift"] > 0.22:
            return alerts
        rr = paths.step(t, d)
        samples.append([t, now, d["circulation_margin"], rr])
        return alerts

    session.recovery.step = capture
    try:
        for t, image in frames(path, item):
            session.step(image, t)
    finally:
        session.close()
    return samples


def store(a):
    a.cache.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    for item in training_inputs()[::-1][a.index :: a.count]:
        dest = a.cache / (item["sha256"] + ".json")
        if dest.exists():
            continue
        source = a.ota if "shard" in item else a.videos
        data = extract(source / item["name"], item, det, depth)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
        tmp.replace(dest)
        print(item["name"], len(data), flush=True)


def examples(sequence):
    from opensight.advance import eligible
    from opensight.approach_history import features, incoming

    previous = {}
    for t, active, _, rr in sequence:
        old = previous
        previous = {}
        if not active:
            continue
        for pair, v in rr:
            identity = incoming(t, old, pair, v)
            if not identity or pair["bridged_ids"]:
                continue
            ids, prior = identity
            previous[ids] = (t, tuple(pair["point"]), 0, v[0], v)
            if eligible(v):
                yield t, features(t, v, prior)


def samples(cache):
    for item in training_inputs():
        seq = json.loads((cache / (item["sha256"] + ".json")).read_text())
        event = item.get("group") == "C"
        for t, x in examples(seq):
            early = event and 0 < float(item["start"]) - t <= 1.5
            yield [int(event), int(early), *x]


def fit(cache, output):
    from opensight._core import Forest
    from sklearn.ensemble import HistGradientBoostingClassifier

    a = np.array(list(samples(cache)), dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite training row")
    x = a[:, 2:]
    y = a[:, 1].astype(bool)
    weight = np.where(a[:, 0] == 1, 0.01, 1.0)
    # Emphasize sustained approaches in ordinary traffic. Context before
    # labeled events is a weaker negative and is never upweighted here.
    weight[~y & (a[:, 0] == 0) & (x[:, 22] > 0.08)] *= 4.0
    weight[y] = weight[~y].sum() / y.sum()
    model = HistGradientBoostingClassifier(
        max_iter=800,
        max_leaf_nodes=45,
        min_samples_leaf=8,
        l2_regularization=0.5,
        learning_rate=0.1,
        early_stopping=False,
        random_state=2525,
    )
    model.fit(x, y, sample_weight=weight)
    trees = [
        [
            (
                int(n["feature_idx"]),
                float(n["num_threshold"]),
                -1 if n["is_leaf"] else int(n["left"]),
                int(n["right"]),
                float(n["value"]),
            )
            for n in tree.nodes
        ]
        for (tree,) in model._predictors
    ]
    bias = float(model._baseline_prediction.item())
    native = Forest(bias, trees)
    np.testing.assert_allclose(
        [native.score(v.tolist()) for v in x], model.decision_function(x), atol=1e-10, rtol=0
    )
    output.write_text(json.dumps({"bias": bias, "trees": trees}, separators=(",", ":")) + "\n")
    print(
        "files, features, rows, positives, trees, SHA256",
        len(training_inputs()),
        x.shape[1],
        len(x),
        int(y.sum()),
        len(trees),
        hashlib.sha256(output.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--videos", type=Path)
    p.add_argument("--ota", type=Path)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.output:
        fit(a.cache, a.output)
    elif not 0 <= a.index < a.count or not a.videos or not a.ota:
        p.error("Supply both media directories and a valid shard")
    else:
        store(a)
