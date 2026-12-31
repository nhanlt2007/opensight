"""Refit the motion ranker using earlier labeled controls and onset windows."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.advance import eligible
from opensight.bev_3d import MetricDepth
from opensight.metric import MetricSession
from opensight.realtime import WorldDetector
from opensight.recovery import Paths

from benchmarks.real.selective_eval import carmel
from train.train_advance import ROOT, extract, plan, rows


def controls(folder, item, det, depth):
    history = Paths()
    values = []

    def capture(ts, d, alerts, threshold, reset=False):
        if reset or d["camera_shift"] > 0.22:
            history.frames.clear()
            history.pairs.clear()
        pairs = history.step(ts, d)
        if d["circulation_margin"] >= 0.55:
            values.extend(
                [0, 0, *v]
                for p, v in pairs
                if eligible(v)
                and not p["bridged_ids"]
                and not (v[4] > 0.9 and max(v[1], v[53]) < 0.38)
            )
        return alerts

    s = MetricSession(10, det, depth, selective=True)
    s.recovery.step = capture
    try:
        for ms, image in carmel(folder / item["name"], item):
            s.step(image, ms / 1000)
    finally:
        s.close()
    return values


def sources():
    extra = sorted(
        (dict(r, group="C") for r in rows(ROOT / "v13/round_plan.csv") if r["group"] == "learn"),
        key=lambda r: r["sha256"],
    )
    ota = [
        r
        for ver in ("v17", "v18", "v19")
        for r in sorted(rows(ROOT / ver / "carmel.csv"), key=lambda r: r["name"])
        if r["label"] == "0"
    ]
    items = plan() + extra + ota
    excluded = (
        rows(ROOT / "v14/holdout.csv")
        + rows(ROOT / "v20/carmel.csv")
        + rows(ROOT / "v21/carmel.csv")
        + rows(ROOT / "v21/events.csv")
    )
    hashes = {r["sha256"] for r in items}
    if len(hashes) != len(items) or not hashes.isdisjoint(r["sha256"] for r in excluded):
        raise ValueError("Repeated training or evaluation file")
    return items


def fit(cache, out, *, items=None, mine=False):
    from opensight._core import Forest
    from sklearn.ensemble import HistGradientBoostingClassifier

    if items is None:
        items = sources()
    data = np.array(
        [
            row
            for item in items
            for row in json.loads((cache / (item["sha256"] + ".json")).read_text())
        ]
    )
    v = data[:, 2:]
    y = data[:, 1].astype(bool)
    # Include the projected contact point to learn common paths through a scene.
    cols = list(range(55))
    w = np.where(data[:, 0] == 1, 0.08, 1.0)
    if mine:
        from opensight.arc import model as arc_model

        # Only confirmed control segments are eligible. Earlier portions of
        # positive videos may contain genuine pre-event motion.
        teacher = arc_model()
        ordinary = np.flatnonzero((data[:, 0] == 0) & ~y)
        hard = [i for i in ordinary if teacher.score(v[i].tolist()) >= -2.5]
        w[hard] *= 4.0
        print("Upweighted control pairs", len(hard))
    w[y] = w[~y].sum() / y.sum()
    model = HistGradientBoostingClassifier(
        max_iter=600,
        max_leaf_nodes=37,
        min_samples_leaf=10,
        l2_regularization=1,
        learning_rate=0.085,
        early_stopping=False,
        random_state=2424 if mine else 2121,
    )
    model.fit(v[:, cols], y, sample_weight=w)
    trees = [
        [
            (
                cols[int(n["feature_idx"])],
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
        [native.score(r.tolist()) for r in v],
        model.decision_function(v[:, cols]),
        atol=1e-10,
        rtol=0,
    )
    out.write_text(json.dumps({"bias": bias, "trees": trees}, separators=(",", ":")) + "\n")
    print(
        "files, samples, positive rows, trees, SHA256",
        len(items),
        len(y),
        int(y.sum()),
        len(trees),
        hashlib.sha256(out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--ota", type=Path)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    if bool(a.videos) != bool(a.ota) or not (a.output or a.videos):
        parser.error("Supply both media folders or --output")
    if a.videos:
        a.cache.mkdir(exist_ok=True, parents=True)
        cv2.setNumThreads(1)
        detector = WorldDetector(threads=2)
        depth = MetricDepth()
        for r in sources():
            values = (
                controls(a.ota, r, detector, depth)
                if "shard" in r
                else extract(a.videos / r["name"], r, detector, depth)
            )
            (a.cache / (r["sha256"] + ".json")).write_text(json.dumps(values))
    if a.output:
        fit(a.cache, a.output)
