"""Rebuild the local approach score using earlier clips, never the v0.9 test split."""

import argparse
import json
from pathlib import Path

import numpy as np
from opensight.participants import rank
from sklearn.ensemble import HistGradientBoostingClassifier

from benchmarks.real.pair_report import rows

PLAN = Path(__file__).resolve().parents[1] / "benchmarks/real/v09/fit.csv"


def extract(roots, dest, *, plan=PLAN, scene_context=False):
    import cv2
    from opensight.approach import Approach
    from opensight.conflict import ConflictNet

    from benchmarks.real.accident_data import selection

    cv2.setNumThreads(1)
    selection(roots["base"])
    labels = {Path(a["path"]).name: a for a in rows(roots["base"] / "metadata-real.csv")}
    dest.mkdir(parents=True, exist_ok=True)
    for row in rows(plan):
        version, group, name = row["version"], row["group"], row["clip"]
        directory = roots[version]
        if version != "base":
            directory /= "unseen" if group in ("fresh", "control") else "highway"
        path = directory / name
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(path)
        label = labels[name] if group == "fresh" else None
        net = ConflictNet(braking=True)
        motion = Approach()
        if scene_context:
            from opensight.encounter import Scene

            scene = Scene()
        frames = []
        impact = 0
        try:
            for _ in range(int(label["accident_frame"]) if label else int(cap.get(7))):
                if not cap.grab():
                    raise ValueError(path)
                ts = cap.get(0) / 1000
                if group == "control" and ts >= 6:
                    break
                if net.history.due is not None and ts + 1e-6 < net.history.due:
                    continue
                peaks = net.step(cap.retrieve()[1], ts)
                if scene_context:
                    context = scene.step(net.history.prev, ts)
                for p, f in motion.extract(ts, peaks, net.zoom.history):
                    frames.append([ts, *p["point"], f + context if scene_context else f])
            if label:
                if not cap.grab():
                    raise ValueError(path)
                impact = cap.get(0) / 1000
        finally:
            cap.release()
        (dest / (path.stem + ".json")).write_text(
            json.dumps([label, impact, frames], allow_nan=False)
        )


def examples(cache, plan=PLAN):
    for row in rows(plan):
        path = cache / (Path(row["clip"]).stem + ".json")
        label, impact, frames = json.loads(path.read_text())
        if label:
            x, y, u, v = (float(label[k]) for k in ("x1", "y1", "x2", "y2"))
        valid = []
        for ts, c, d, features in frames:
            positive = bool(label and 0 < impact - ts < 1.3 and x <= c <= u and y <= d <= v)
            if (
                label
                and not positive
                and impact - ts < 2
                and x - 0.075 <= c <= u + 0.075
                and y - 0.075 <= d <= v + 0.075
            ):
                continue
            valid.append((features, positive))
        count = sum(p for _, p in valid)
        for features, positive in valid:
            yield (
                features,
                positive,
                1.0 / max(count, 4) if positive else 1.0 / max(100, len(valid) - count),
            )


def fit(cache, plan=PLAN):
    features, truth, weights = zip(*examples(cache, plan))
    x, y, w = map(np.asarray, (features, truth, weights))
    if not y.any() or y.all() or not np.isfinite(x).all():
        raise ValueError("Invalid features or training classes")
    w[y] *= w[~y].sum() / w[y].sum()
    w *= len(w) / w.sum()
    print("motion samples", len(y), "positive", y.sum(), flush=True)
    model = HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.08,
        max_leaf_nodes=12,
        min_samples_leaf=40,
        l2_regularization=6.0,
        early_stopping=False,
        random_state=909,
    )
    model.fit(x, y, sample_weight=w)
    trees = []
    for (predictor,) in model._predictors:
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
    result = {"bias": float(model._baseline_prediction.item()), "trees": trees}
    np.testing.assert_allclose(
        model.decision_function(x), [rank(result, values) for values in features], atol=1e-8
    )
    print("All exported margins match", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--data",
        type=Path,
        help="Extract raw features from accident, v06, first and final subdirectories",
    )
    args = parser.parse_args()
    if args.data:
        extract(
            {
                k: args.data / d
                for k, d in [
                    ("base", "accident"),
                    ("v06", "v06"),
                    ("v07", "first"),
                    ("v07/final", "final"),
                ]
            },
            args.cache,
        )
    args.output.write_text(
        json.dumps(fit(args.cache), separators=(",", ":"), allow_nan=False) + "\n"
    )
