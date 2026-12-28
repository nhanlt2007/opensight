"""Local temporal evidence for fixed-view traffic. No video metadata enters the scorer."""

from collections import deque
from math import dist

import numpy as np


def motion_patch(history, point):
    """Measure coherence, speed changes and radial flow around the peak."""
    import cv2

    _, h, w = history[-1].shape
    x, y = round(point[0] * w), round(point[1] * h)
    r = 20
    patch = np.zeros((2, 3, 40, 40), np.float32)
    for k, im in enumerate((history[-4], history[-1])):
        left, right = max(0, x - r), min(w, x + r)
        top, bottom = max(0, y - r), min(h, y + r)
        patch[k, :, top - y + r : bottom - y + r, left - x + r : right - x + r] = im[
            :, top:bottom, left:right
        ]
    grid = (
        cv2.resize(
            patch.reshape(6, 40, 40).transpose(1, 2, 0), (10, 10), interpolation=cv2.INTER_AREA
        )
        .transpose(2, 0, 1)
        .reshape(2, 3, 10, 10)
    )
    vx, vy, edge = grid[:, 0], grid[:, 1], grid[:, 2]
    speed = np.sqrt(vx * vx + vy * vy)
    dot = -(vx * XX + vy * YY)
    delta = np.hypot(vx[1] - vx[0], vy[1] - vy[0])
    parts = []
    for area in (np.s_[:, 2:8, 2:8], np.s_[:, :, :]):
        weight = (speed[area] + 0.01).sum((1, 2))
        coherence = np.hypot(vx[area].sum((1, 2)), vy[area].sum((1, 2))) / weight
        for features in (
            speed[area].mean((1, 2)),
            speed[area].max((1, 2)),
            coherence,
            edge[area].mean((1, 2)),
            np.maximum(dot[area], 0).sum((1, 2)) / weight,
            np.maximum(-dot[area], 0).sum((1, 2)) / weight,
        ):
            parts.extend(features.tolist())
    parts.extend([float(delta.mean()), float(delta.max())])
    return parts


YY, XX = np.indices((10, 10), dtype=np.float32) - 4.5
LENGTH = np.hypot(XX, YY)
XX /= LENGTH
YY /= LENGTH


class Approach:
    def __init__(self):
        self.recent = deque(maxlen=45)

    def extract(self, ts, peaks, history):
        if self.recent and not 0 < ts - self.recent[-1][0] <= 0.35:
            self.recent.clear()
        if len(history) < 4:
            self.recent.clear()
            return []
        while self.recent and ts - self.recent[0][0] > 1.2:
            self.recent.popleft()
        result = []
        for p in peaks:
            if p["logit"] < 0:
                continue
            x = p["point"]
            s = p["score"]
            b = p.get("braking_rank", -5.0)
            flow = p.get("convergence", 0.0)
            values = [s, p["logit"], b, p.get("braking_rank_prior", -5.0), flow]
            for radius in (0.07, 0.17):
                near = [
                    (ts - t, dist(x, q), u, v, w)
                    for t, q, u, v, w in self.recent
                    if dist(x, q) <= radius
                ]
                prior = [row for row in near if row[0] <= 0.36]
                for group in (near, prior):
                    values.extend(
                        [
                            len(group),
                            min((a[1] for a in group), default=radius),
                            max((a[2] for a in group), default=-1.0),
                            max((a[3] for a in group), default=-5.0),
                            max((a[4] for a in group), default=0.0),
                            sum(a[2] > 0.5 and a[3] > 0 for a in group),
                        ]
                    )
            result.append((p, values + motion_patch(history, x)))
        self.recent.extend(
            (ts, p["point"], p["score"], p.get("braking_rank", -5.0), p.get("convergence", 0.0))
            for p in peaks
        )
        return result


class Background:
    """Estimate camera-wide disturbance from block changes, not a camera label."""

    def __init__(self):
        self.prev = None
        self.time = None
        self.levels = deque(maxlen=8)

    def update(self, gray, ts):
        import cv2

        if self.time is None or not 0 < ts - self.time <= 0.35:
            self.levels.clear()
            self.prev = None
        if self.prev is not None:
            diff = cv2.absdiff(self.prev, gray)
            blocks = cv2.resize(diff, (16, 9), interpolation=cv2.INTER_AREA)
            self.levels.append(float(np.mean(blocks > 9)))
        self.prev = gray
        self.time = ts
        return sum(self.levels) / max(len(self.levels), 1)


class LocalEvidence:
    """Estimate the reliability of local approach relative to wider motion."""

    def __init__(self):
        import json
        from pathlib import Path

        self.model = json.loads(Path(__file__).with_name("approach.json").read_text())
        self.background = Background()
        self.extractor = Approach()
        self.history = deque(maxlen=24)

    def measure(self, ts, peaks, net):
        from .participants import rank

        history = net.zoom.history
        if not history or self.history and not 0 < ts - self.history[-1][0] <= 0.35:
            self.history.clear()
        level = self.background.update(net.history.prev, ts)
        samples = self.extractor.extract(ts, peaks, history)
        current = []
        for p, f in samples:
            at = p["point"]
            margin = rank(self.model, f)
            prior = max(
                (
                    score
                    for t, x, score in self.history
                    if 0.04 < ts - t < 0.48 and dist(at, x) < 0.07
                ),
                default=-3.0,
            )
            support = 0.7 * margin + 0.3 * prior + 0.12 * f[0] + 0.15 * min(3.0, f[4])
            current.append({"point": at, "margin": margin, "support": support})
        self.history.extend((ts, r["point"], r["margin"]) for r in current)
        return level, current


def combine(alerts, details, level, measurements, threshold, *, protect_pairs=True):
    """Apply one background penalty to all routes. Emit at most one alert per local peak."""
    from .alerts import COLLISION

    penalty = min(4.0, 32 * max(0.0, level - 0.05))
    adjustment = threshold - 1.5
    other = [a for a in alerts if a["kind"] != COLLISION]
    original = [a for a in alerts if a["kind"] == COLLISION]
    output = []
    used = set()
    for sample in sorted(measurements, key=lambda p: -p["support"]):
        point = sample["point"]
        evidence = sample["support"] - penalty
        old = next((a for a in original if a["point"] == point), None)
        candidates = []
        for pair in details["image_pairs"]:
            key = tuple(sorted(pair["image_ids"]))
            error = dist(point, pair["point"])
            if key in used or error > 0.075:
                continue
            # Dense, coherent traffic also activates the background detector.
            # Preserve a corroborated swept contact even when that penalty dominates.
            protected = (
                protect_pairs
                and pair["confirmed"]
                and pair.get("consistent")
                and pair["evidence"] >= 2.0
                and level <= 0.18
                and sample["support"] >= 0.5 + adjustment
                and error <= 0.055
            )
            if (
                protected
                or pair["confirmed"]
                and evidence + 0.4 * min(3.0, pair["evidence"]) >= 0.2 + adjustment
                or pair.get("consistent")
                and pair["evidence"] >= 0.15
                and evidence >= 1.35 + adjustment
                and error <= 0.045
            ):
                candidates.append((pair["evidence"] - 10 * error, pair))
        if candidates:
            pair = max(candidates, key=lambda a: a[0])[1]
            used.add(tuple(sorted(pair["image_ids"])))
            event = dict(pair, kind=COLLISION, source="image_pair", horizon_s=1.3, confirmed=True)
        elif old and evidence >= 0.65 + adjustment:
            event = old.copy()
        elif evidence >= 2.55 + adjustment:
            event = {
                "source": "localized_motion",
                "ids": (),
                "point": point,
                "evidence": evidence,
                "kind": COLLISION,
                "horizon_s": 1.3,
            }
        else:
            continue
        if any(dist(event["point"], a["point"]) < 0.04 for a in output):
            continue
        event["local_support"] = sample["support"]
        event["background_penalty"] = penalty
        output.append(event)
    return output + other


def verify_visibility(alerts, tracks, gray):
    """In dim scenes require spatial corroboration for anonymous motion alarms."""
    from .alerts import COLLISION

    kept, rejected = [], []
    dim = None
    for event in alerts:
        if (
            event["kind"] != COLLISION
            or len(set(event.get("image_ids", ()))) >= 2
            or len(set(event.get("ids", ()))) >= 2
        ):
            kept.append(event)
            continue
        if dim is None:
            dim = np.median(gray) <= 64
        if dim:
            nearby = {
                track["id"]
                for track in tracks
                for x, y, u, v in [track["box"]]
                if dist(event["point"], ((x + u) / 2, (y + v) / 2)) <= 0.12
            }
            if len(nearby) < 2:
                rejected.append(event)
                continue
        kept.append(event)
    return kept, rejected
