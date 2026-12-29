"""Causal frame context for separating local conflicts from whole-image motion."""

from collections import deque

import numpy as np


class Scene:
    def __init__(self):
        self.samples = deque(maxlen=8)
        self.previous = self.last = None

    def step(self, gray, ts):
        import cv2

        if self.last is None or not 0 < ts - self.last <= 0.35:
            self.samples.clear()
            self.previous = None
        if self.previous is not None:
            diff = cv2.absdiff(gray, self.previous)
            if cv2.mean(diff)[0] > 42:
                self.samples.clear()
            else:
                self.samples.append(cv2.resize(diff, (16, 9), interpolation=cv2.INTER_AREA))
        self.previous, self.last = gray, ts
        if not self.samples:
            return [0.0] * 10
        recent = np.mean(self.samples, axis=0)
        border = np.concatenate([recent[0], recent[-1], recent[1:-1, 0], recent[1:-1, -1]])
        return [
            float(v)
            for v in (
                recent.mean(),
                recent.std(),
                recent.max(),
                (recent > 6).mean(),
                (recent > 14).mean(),
                border.mean(),
                (border > 8).mean(),
                recent[:3].mean(),
                recent[-3:].mean(),
                self.samples[-1].mean(),
            )
        ]


def camera_shift(previous, gray):
    """Fraction of background corners moving between two motion updates."""
    import cv2

    corners = cv2.goodFeaturesToTrack(previous, 96, 0.016, 8)
    if corners is None:
        return 0.0
    nxt, status, error = cv2.calcOpticalFlowPyrLK(
        previous, gray, corners, None, winSize=(13, 13), maxLevel=2
    )
    x, y = corners[:, 0].T
    valid = (status[:, 0] > 0) & (error[:, 0] < 25) & ((abs(x - 128) > 65) | (abs(y - 72) > 40))
    if valid.sum() < 8:
        return 0.0
    delta = (nxt - corners)[valid, 0]
    return float(np.mean((delta**2).sum(axis=1) > 0.65**2))


class Encounter:
    """Jointly rank contact location, two observed vehicles and local flow."""

    def __init__(self):
        import json
        from pathlib import Path

        from .approach import Approach

        self.scene = Scene()
        self.features = Approach()
        self.model = json.loads(Path(__file__).with_name("encounter.json").read_text())
        self.memory = deque(maxlen=24)
        self.shifts = deque(maxlen=8)

    def measure(self, ts, peaks, net):
        from math import dist

        from .participants import rank

        gray = net.history.prev
        history = net.zoom.history
        if (
            not history
            or self.scene.last is None
            or not 0 < ts - self.scene.last <= 0.35
            or self.scene.previous.shape != gray.shape
        ):
            self.memory.clear()
            self.shifts.clear()
            self.scene = Scene()
            self.features.recent.clear()
        if self.scene.previous is not None:
            self.shifts.append((ts, camera_shift(self.scene.previous, gray)))
        context = self.scene.step(gray, ts)
        moving = [value for t, value in self.shifts if ts - t < 0.63]
        shift = sum(moving) / max(1, len(moving))
        samples = []
        for p, features in self.features.extract(ts, peaks, history):
            point = p["point"]
            margin = rank(self.model, features + context)
            prior = [
                r
                for t, r in self.memory
                if 0.04 < ts - t < 0.55 and dist(point, r["point"]) < 0.072
            ]
            prev = max((r["margin"] for r in prior), default=-3.0)
            flow = features[4]
            last = max((r["convergence"] for r in prior), default=0.0)
            support = 0.65 * margin + 0.35 * prev + 0.12 * features[0]
            support += 0.25 * (min(2.5, flow) + min(2.5, last)) + 0.5 * min(1, flow, last)
            penalty = 12 * max(shift - 0.22, 0) + 4 * max(context[3] - 0.22, 0)
            samples.append(
                {
                    "point": point,
                    "margin": margin,
                    "support": support - penalty,
                    "convergence": flow,
                    "counterflow": max(last, flow),
                    "prior": bool(prior),
                    "background_penalty": penalty,
                }
            )
        self.memory.extend((ts, r) for r in samples)
        return context[3], shift, samples


def describe(f):
    """Convert the pair feature vector to geometry used in the decision trace."""
    return {
        "crossing": bool(f[8]),
        "miss_widths": f[6],
        "alignment": f[5],
        "closing": f[4],
        "size_ratio": f[14],
        "persistence": f[30],
        "drift": f[31],
        "residual": f[18],
        "approach_s": f[7],
    }


def choose_pair(pairs, point):
    """Return a single spatially supported pair, abstaining on near ties."""
    from math import dist

    choices = []
    for pair in pairs:
        g = pair["geometry"]
        err = dist(point, pair["point"])
        if (
            len(set(pair["image_ids"])) != 2
            or err > 0.072
            or not g["crossing"]
            or g["miss_widths"] > 0.78
            or g["alignment"] < 0.62
            or g["residual"] > 0.75
            or g["size_ratio"] < 0.09
            or g["closing"] < 0.45
        ):
            continue
        repeat = g["persistence"] >= 0.08 and g["drift"] < 0.065
        if not (repeat or pair["confirmed"] or g["closing"] > 2.0 and g["miss_widths"] < 0.40):
            continue
        quality = (
            0.46 * max(-3.0, min(3.0, pair["evidence"]))
            + 0.65 * repeat
            + 0.5 * g["alignment"]
            - g["miss_widths"]
            - 0.4 * g["residual"]
            - 14 * err
        )
        choices.append((quality, pair))
    choices.sort(key=lambda t: -t[0])
    if not choices:
        return None
    best, pair = choices[0]
    if best < -0.9 or (len(choices) > 1 and best - choices[1][0] < 0.18):
        return None
    return pair, best


def resolve(alerts, details, measurements, threshold):
    from math import dist

    from .alerts import COLLISION

    other = [a for a in alerts if a["kind"] != COLLISION]
    output = []
    used = set()
    offset = threshold - 1.5
    for sample in sorted(measurements, key=lambda p: -p["support"]):
        point = sample["point"]
        risk = sample["support"]
        flow = sample["counterflow"]
        choice = choose_pair(details["image_pairs"], point)
        if choice:
            pair, quality = choice
            ids = set(pair["image_ids"])
            if used & ids:
                continue
            # Projected contact resolves off-center peaks. Do not invent a metric TTC.
            risk += 0.65 * min(1.5, quality)
            if (
                details.get("occlusion_aware")
                and pair.get("cross_traffic")
                and details["camera_shift"] <= 0.22
                and (pair["geometry"]["closing"] >= 2 or pair["geometry"]["persistence"] >= 0.25)
            ):
                risk += min(2.5, max(0, offset)) + 0.8
            if risk < offset + 0.15 + 0.7 * max(0, 1 - flow):
                continue
            contact = tuple(0.6 * x + 0.4 * y for x, y in zip(pair["point"], point))
            event = dict(
                pair,
                source="image_pair",
                confirmed=True,
                point=contact,
                pair_evidence=pair["evidence"],
                pair_quality=quality,
            )
        else:
            if details.get("occlusion_aware"):
                from .occlusion import motion_adjustment

                risk += motion_adjustment(
                    sample, details["camera_shift"], details.get("view_adjustment", 0)
                )
            if not sample["prior"] or risk < offset + 1.15 + 2.1 * max(0, 1 - flow):
                continue
            ids = set()
            event = {"point": point, "ids": (), "source": "localized_motion"}
        if any(dist(event["point"], a["point"]) < 0.06 for a in output):
            continue
        used.update(ids)
        event.update(
            kind=COLLISION,
            evidence=risk,
            horizon_s=1.3,
            local_support=sample["support"],
            background_penalty=sample["background_penalty"],
        )
        output.append(event)
    # Fast, stable contact may lack a nearby motion peak after a brief occlusion.
    # This path requires its own time history and cannot fire on a parallel queue.
    if details.get("camera_shift", 1.0) <= 0.22:
        for pair in details["image_pairs"]:
            g = pair["geometry"]
            if pair.get("bridged_ids"):
                continue
            if not (
                pair["evidence"] >= 1.5 + offset
                and g["crossing"]
                and g["closing"] >= 2.5
                and g["alignment"] >= 0.97
                and g["miss_widths"] <= 0.22
                and g["drift"] <= 0.025
                and g["residual"] < 0.25
                and g["size_ratio"] >= 0.25
                and 0.10 <= g["approach_s"] <= 0.65
                and g["persistence"] >= 0.25
            ):
                continue
            match = choose_pair(details["image_pairs"], pair["point"])
            if not match or match[0] is not pair or used.intersection(pair["image_ids"]):
                continue
            if any(dist(pair["point"], a["point"]) < 0.06 for a in output):
                continue
            used.update(pair["image_ids"])
            output.append(
                dict(
                    pair,
                    kind=COLLISION,
                    source="image_pair",
                    horizon_s=1.5,
                    confirmed=True,
                    geometry_only=True,
                    pair_quality=match[1],
                )
            )
    return output + other
