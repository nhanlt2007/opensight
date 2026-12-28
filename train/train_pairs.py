"""Fit a weakly supervised interaction ranker from real tracked image pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
from opensight.participants import PairHistory, rank
from sklearn.ensemble import HistGradientBoostingClassifier


def examples(label, impact, frames):
    memory = PairHistory()
    if label:
        x, y, u, v = (float(label[k]) for k in ("x1", "y1", "x2", "y2"))
    for ts, items in frames:
        memory.extend(ts, items)
        for p in items:
            i, j = p["point"]
            positive = bool(label and 0 < impact - ts <= 1.3 and x <= i <= u and y <= j <= v)
            if (
                label
                and not positive
                and 0 < impact - ts <= 1.8
                and x - 0.05 < i < u + 0.05
                and y - 0.05 < j < v + 0.05
            ):
                continue
            yield p["features"], positive


def fit(data):
    xs = []
    ys = []
    weights = []
    for label, impact, frames in data:
        examples_for_clip = list(examples(label, impact, frames))
        n = sum(y for _, y in examples_for_clip)
        for features, y in examples_for_clip:
            xs.append(features)
            ys.append(y)
            weights.append(
                (1.5 if label["type"] == "rear-end" else 1.0) / max(4, n)
                if y
                else 1.0 / max(60, len(examples_for_clip) - n)
            )
    x = np.asarray(xs)
    y = np.asarray(ys)
    w = np.asarray(weights)
    w[y] *= w[~y].sum() / w[y].sum()
    w *= len(w) / w.sum()
    print("pairs", len(y), "spatial positives", int(y.sum()), flush=True)
    estimator = HistGradientBoostingClassifier(
        max_iter=85,
        max_leaf_nodes=8,
        min_samples_leaf=38,
        learning_rate=0.07,
        early_stopping=False,
        l2_regularization=4.0,
        random_state=808,
    )
    estimator.fit(x, y, sample_weight=w)
    trees = []
    for (predictor,) in estimator._predictors:
        tree = []
        for node in predictor.nodes:
            tree.append(
                [
                    int(node["feature_idx"]),
                    float(node["num_threshold"]),
                    -1 if node["is_leaf"] else int(node["left"]),
                    int(node["right"]),
                    float(node["value"]),
                ]
            )
        trees.append(tree)
    result = {"bias": float(estimator._baseline_prediction.item()), "trees": trees}
    np.testing.assert_allclose(
        estimator.decision_function(x), [rank(result, a) for a in xs], atol=1e-8
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    from benchmarks.real.pair_report import ROOT, rows

    sources = [
        args.cache / f"{i:04d}-{row['clip']}.json" for i, row in enumerate(rows(ROOT / "train.csv"))
    ]
    if set(sources) != set(args.cache.glob("*.json")):
        raise ValueError("Training cache does not match v0.8 manifest")
    args.out.write_text(
        json.dumps(fit(json.loads(p.read_text()) for p in sources), separators=(",", ":")) + "\n"
    )
