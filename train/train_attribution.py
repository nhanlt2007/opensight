"""Fit contact rankers on archived development replays only. See docs/attribution.md."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from opensight.attribution import Evidence
from opensight.participants import rank
from sklearn.ensemble import GradientBoostingClassifier

PLAN = Path(__file__).resolve().parents[1] / "benchmarks/real/v12/development.csv"


def manifest():
    with PLAN.open() as stream:
        return list(csv.DictReader(stream))


def extract(media, metadata, root):
    """Regenerate development features with frozen 0.11 settings."""
    import cv2
    from opensight.bev_3d import MetricDepth
    from opensight.realtime import WorldDetector

    from benchmarks.real.accident_data import selection
    from benchmarks.real.pair_eval import replay

    selection(metadata)
    with (metadata / "metadata-real.csv").open() as stream:
        labels = {Path(a["path"]).name: a for a in csv.DictReader(stream)}
    cv2.setNumThreads(1)
    detector, depth = WorldDetector(threads=2), MetricDepth()
    root.mkdir(exist_ok=True, parents=True)
    for row in manifest():
        version, name, kind = row["version"], row["name"], row["type"]
        source = media / version / ("highway" if kind == "normal" else "unseen") / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(source)
        label = labels[name] if kind != "normal" else {"type": "normal"}
        frames = []

        def observe(n, ts, report, buffer=frames):
            if "approaches" in report:
                buffer.append(
                    [
                        ts,
                        {
                            k: report[k]
                            for k in (
                                "camera_shift",
                                "background_activity",
                                "approaches",
                                "image_tracks",
                                "image_pairs",
                                "motion_peaks",
                            )
                        },
                    ]
                )

        result = replay(
            source,
            detector,
            depth,
            None if kind in ("normal", "single") else label,
            kind == "single",
            None,
            visibility=True,
            final=True,
            protect_pairs=True,
            joint=True,
            view_aware=True,
            bridge=True,
            attribution=False,
            observe=observe,
            control_duration=4,
        )
        (root / (source.stem + ".json")).write_text(json.dumps([version, label, result, frames]))


def examples(root):
    for row in manifest():
        path = root / (Path(row["name"]).stem + ".json")
        version, label, result, frames = json.loads(path.read_text())
        if version != row["version"] or label["type"] != row["type"]:
            raise ValueError(path)
        model = Evidence()
        for ts, d in frames:
            for branch, items in enumerate(model.step(ts, d, d["approaches"], d["motion_peaks"])):
                for item, features in items:
                    x, y = item["point"]
                    positive = bool(
                        result["impact_s"]
                        and 0 < result["impact_s"] - ts <= 1.5
                        and float(label["x1"]) <= x <= float(label["x2"])
                        and float(label["y1"]) <= y <= float(label["y2"])
                    )
                    yield branch, path.stem, label["type"], positive, features


def export(model):
    trees = []
    for (estimator,) in model.estimators_:
        t = estimator.tree_
        trees.append(
            [
                [
                    int(t.feature[i]),
                    float(t.threshold[i]),
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                    float(t.value[i, 0, 0] * model.learning_rate),
                ]
                for i in range(t.node_count)
            ]
        )
    return {
        "bias": float(np.log(model.init_.class_prior_[1] / model.init_.class_prior_[0])),
        "trees": trees,
    }


def fit(root, output, validate):

    data = list(examples(root))
    models = []
    for branch in [0, 1]:
        names, kinds, labels, values = zip(*(a[1:] for a in data if a[0] == branch))
        y = np.array(labels)
        x = np.array(values, np.float32)
        train = np.array(
            [
                not validate
                or hashlib.sha256((n if n.startswith("negative_") else n[:11]).encode()).digest()[0]
                >= 64
                for n in names
            ]
        )
        weight = np.where(y, np.where(np.array(kinds) == "rear-end", 1.6, 1.0), 1.0)
        weight[y] *= (~y[train]).sum() / weight[y & train].sum()
        clf = GradientBoostingClassifier(
            n_estimators=72,
            max_depth=3,
            min_samples_leaf=18,
            learning_rate=0.075,
            random_state=1212,
        )
        clf.fit(x[train], y[train], sample_weight=weight[train])
        result = export(clf)
        scores = clf.decision_function(x)
        np.testing.assert_allclose(scores, [rank(result, v) for v in x], atol=1e-8)
        print("branch", branch, "training samples", sum(train), "positive", sum(train & y))
        if validate:
            for k in sorted(set(kinds)):
                hit = {}
                for key, kind, t, r, s in zip(names, kinds, train, labels, scores):
                    if t or kind != k:
                        continue
                    hit.setdefault(key, -10.0)
                    if r or k in ("single", "normal"):
                        hit[key] = max(hit[key], s)
                print(
                    k,
                    len(hit),
                    [int(sum(s > q for s in hit.values())) for q in [-2, -1, 0, 1, 2, 3]],
                )
        models.append(result)
    output.write_text(json.dumps(models, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--extract", nargs=2, metavar=("MEDIA", "METADATA"), type=Path)
    args = parser.parse_args()
    if args.extract:
        extract(*args.extract, args.root)
    fit(args.root, args.output, args.validate)
