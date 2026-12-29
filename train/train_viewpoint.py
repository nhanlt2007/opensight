"""Learn coarse viewpoint from earlier normal recordings only."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.participants import rank
from opensight.viewpoint import layout
from sklearn.ensemble import ExtraTreesClassifier

from benchmarks.real.pair_report import rows

VERSIONS = ("v06", "v07", "v07/final", "v08", "v09", "v09/final", "v09/check")
GROUPS = ("elevated", "excluded", "street", "lowlight")


def examples(data):
    for version in VERSIONS:
        for row in rows(
            Path(__file__).resolve().parents[1] / "benchmarks/real" / version / "manifest.csv"
        ):
            group = row["group"]
            if group not in GROUPS:
                continue
            p = data / version / "highway" / row["name"]
            cap = cv2.VideoCapture(str(p))
            ok, image = cap.read()
            cap.release()
            if not ok:
                raise ValueError(p)
            yield (version, group, p.name, layout(image))


def train(items):
    ordered = sorted(items, key=lambda a: a[:3])
    x = np.asarray([a[3] for a in ordered], np.float32)
    y = np.array([a[1] != "elevated" for a in ordered])
    print("normal views", len(y), "elevated", sum(~y))
    model = ExtraTreesClassifier(
        n_estimators=96, max_depth=10, min_samples_leaf=2, random_state=100, class_weight="balanced"
    )
    model.fit(x, y)
    trees = []
    for t in model.estimators_:
        tree = t.tree_
        nodes = []
        for i in range(tree.node_count):
            votes = tree.value[i, 0]
            nodes.append(
                [
                    int(tree.feature[i]),
                    float(tree.threshold[i]),
                    int(tree.children_left[i]),
                    int(tree.children_right[i]),
                    float(votes[1] / votes.sum() / len(model.estimators_)),
                ]
            )
        trees.append(nodes)
    result = {"bias": 0, "trees": trees}
    np.testing.assert_allclose(
        model.predict_proba(x)[:, 1], [rank(result, r) for r in x], atol=1e-8
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(train(examples(args.data)), separators=(",", ":")) + "\n")
