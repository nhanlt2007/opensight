"""Weak supervision from event intervals and ACCIDENT impact regions."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from opensight.circulation import Interactions
from opensight.participants import rank
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from train.train_attribution import export
from train.train_circulation import ROOT, rows


def extract(data, metadata, cache):
    import hashlib

    from opensight.bev_3d import MetricDepth
    from opensight.metric import MetricSession
    from opensight.realtime import WorldDetector

    labels = {Path(r["path"]).name: r for r in rows(metadata / "metadata-real.csv")}
    cv2.setNumThreads(1)
    det = WorldDetector(threads=2)
    depth = MetricDepth()
    for version, r in plan():
        name = r["name"]
        folder = (
            version + "/unseen"
            if version != "v13"
            else ("v5/normal" if r["group"] == "A" else "v13/round")
        )
        path = data / folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(path)
        learn = r["group"] == "learn"
        label = [float(r["start"]), float(r["end"])] if learn else labels.get(name, {})
        c = cv2.VideoCapture(str(path))
        session = MetricSession(c.get(5), det, depth, circulation=False)
        frames = []
        n = 0
        try:
            while True:
                ok, im = c.read()
                if not ok:
                    break
                ts = c.get(0) / 1e3
                if learn:
                    if ts > label[1] + 0.5:
                        break
                    if im.shape[1] > 1280:
                        im = cv2.resize(im, (1280, round(1280 * im.shape[0] / im.shape[1])))
                elif label and (
                    n >= int(label["accident_frame"]) or label["type"] == "single" and ts >= 3
                ):
                    break
                report = session.step(im, ts)[0]
                if "approaches" in report:
                    frames.append(
                        (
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
                        )
                    )
                n += 1
        finally:
            session.close()
            c.release()
        dest = cache / ("learn" if learn else "traces")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / (path.stem + ".json")).write_text(json.dumps([label, None, frames]))


def plan():
    for version in ["v12", "v12/check", "v13"]:
        for r in rows(ROOT / version / ("round_plan.csv" if version == "v13" else "manifest.csv")):
            if version != "v13" or int(r["dev"]):
                yield version, r


def examples(cache):
    for _, r in plan():
        path = (
            cache
            / ("learn" if r["group"] == "learn" else "traces")
            / (Path(r["name"]).stem + ".json")
        )
        label, _, frames = json.loads(path.read_text())
        state = Interactions()
        for ts, d in frames:
            for p, values in state.step(ts, d):
                x, y = p["point"]
                if isinstance(label, list):
                    positive = label[0] - 1.5 <= ts <= label[1]
                    group = "C"
                else:
                    group = label.get("type", "A")
                    positive = (
                        group not in ("A", "single")
                        and 0 < float(label["accident_time"]) - ts <= 1.5
                        and float(label["x1"]) <= x <= float(label["x2"])
                        and float(label["y1"]) <= y <= float(label["y2"])
                    )
                yield path.stem, group, positive, values


def fit(cache, output, validate):
    names, kinds, y, x = map(np.array, zip(*examples(cache)))
    x = x.astype(np.float32)
    print(len(x), sum(y), flush=True)

    def train(indices):
        w = np.where(kinds[indices] == "rear-end", 2.0, 1.0)
        w[y[indices]] *= w[~y[indices]].sum() / w[y[indices]].sum()
        return GradientBoostingClassifier(
            n_estimators=90,
            max_depth=3,
            min_samples_leaf=18,
            learning_rate=0.075,
            random_state=1313,
        ).fit(x[indices], y[indices], sample_weight=w)

    if validate:
        scores = np.zeros(len(x))
        for tr, va in GroupKFold(5).split(x, y, names):
            scores[va] = train(tr).decision_function(x[va])
        for k in sorted(set(kinds)):
            use = (kinds == k) & (y | (k in ["A", "single"]))
            v = [scores[use & (names == name)].max() for name in set(names[use])]
            if v:
                print(k, len(v), np.percentile(v, [0, 25, 50, 75, 90, 95, 100]))
    model = train(np.arange(len(y)))
    result = export(model)
    np.testing.assert_allclose(
        model.decision_function(x), [rank(result, row) for row in x], atol=1e-7
    )
    output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--extract", type=Path, nargs=2, metavar=("DATA", "METADATA"))
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    if args.extract:
        extract(*args.extract, args.cache)
    fit(args.cache, args.output, args.validate)
