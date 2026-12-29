"""Fixed-camera circulation screening and causal vehicle-pair verification."""

from collections import deque
from math import dist, hypot

import numpy as np


def descriptor(image):
    """Spatial edge orientations, local texture and contrast on a common raster."""
    import cv2

    small = cv2.resize(image, (192, 112), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    def pool(channel):
        return cv2.resize(channel.astype(np.float32), (6, 4), interpolation=cv2.INTER_AREA).ravel()

    values = []
    for scale in (1, 2):
        g = gray if scale == 1 else cv2.resize(gray, (96, 56), interpolation=cv2.INTER_AREA)
        gx, gy = [cv2.Sobel(g, cv2.CV_32F, k, 1 - k) for k in (1, 0)]
        length, angle = cv2.cartToPolar(gx, gy)
        bins = (angle * (8 / np.pi)).astype(int) % 8
        hist = np.stack([pool(length * (bins == i)) for i in range(8)])
        values.extend([hist.ravel(), (hist / (1 + hist.sum(axis=0))).ravel()])
    for channel in [gray, hsv[:, :, 1], cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 0))]:
        values.append(pool(channel))
    return np.concatenate(values)


class Scene:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.mean, self.scale, self.support, self.coef, self.gamma, self.bias = [
                f[k] for k in ("mean", "scale", "support", "coef", "gamma", "bias")
            ]

    def score(self, x):
        delta = self.support - (x - self.mean) / self.scale
        return float(
            self.bias + self.coef @ np.exp(-self.gamma * np.einsum("ij,ij->i", delta, delta))
        )


def relative(p):
    a, b = p["participant_boxes"]
    return tuple(
        (a[i] + a[i + 2] - b[i] - b[i + 2]) / max(1e-6, a[i + 2] - a[i] + b[i + 2] - b[i])
        for i in (0, 1)
    )


def bend(history, ts, p):
    """Recompute the miss after a bounded change of relative velocity."""
    x, y = relative(p)
    sep = hypot(x, y)
    if len(history) < 2:
        return sep, 0.0, 0.0, sep
    t0, u, v = history[0]
    t1, a, b = history[len(history) // 2]
    if min(t1 - t0, ts - t1) < 0.04:
        return sep, 0.0, 0.0, sep
    vx, vy = (x - a) / (ts - t1), (y - b) / (ts - t1)
    ax, ay = (a - u) / (t1 - t0), (b - v) / (t1 - t0)
    # Extrapolate only a fraction of the acceleration to limit box jitter.
    dt = min(0.55, max(0.0, p["geometry"]["approach_s"]))
    k = min(0.5 * dt * dt / (ts - t0), 0.25 * dt)
    miss = hypot(x + dt * vx + k * (vx - ax), y + dt * vy + k * (vy - ay))
    return sep, hypot(u, v) - sep, -(x * vx + y * vy) / max(1e-6, sep), miss


class Interactions:
    def __init__(self):
        self.history = deque(maxlen=9)

    def step(self, ts, d):
        if self.history and not 0 < ts - self.history[-1][0] <= 0.35:
            self.history.clear()
        while self.history and ts - self.history[0][0] > 0.65:
            self.history.popleft()
        state = {
            t["id"]: t["box"]
            for t in d["image_tracks"]
            if not t.get("bridged") and not t.get("reacquired")
        }
        result = []
        for p in d["image_pairs"]:
            key = tuple(p["image_ids"])
            # Recover both observed paths before the first swept contact.
            # Never let a projected observation confirm its own prediction.
            h = [
                (t, *relative({"participant_boxes": [boxes[i] for i in key]}))
                for t, boxes, _ in self.history
                if all(i in boxes for i in key)
            ]
            sep, drop, closing, miss = bend(h, ts, p)
            g = p["geometry"]
            point = p["point"]
            near = [s for s in d["approaches"] if dist(point, s["point"]) < 0.09]
            prev = [
                s
                for _, _, samples in self.history
                for s in samples
                if dist(point, s["point"]) < 0.09
            ]
            x = [
                len(h),
                sep,
                drop,
                closing,
                miss,
                p["contact_margin"],
                p["gap_drop"],
                p["evidence"],
                p["heading_cosine"],
                p["slower_speed"],
                p["approach_history_s"],
                bool(p["bridged_ids"]),
                *[
                    g[k]
                    for k in (
                        "crossing",
                        "miss_widths",
                        "alignment",
                        "closing",
                        "size_ratio",
                        "persistence",
                        "drift",
                        "residual",
                        "approach_s",
                    )
                ],
                d["camera_shift"],
                d["background_activity"],
            ]
            for samples in (near, prev):
                x.extend(
                    [
                        len(samples),
                        *[
                            max((s[k] for s in samples), default=-6.0)
                            for k in (
                                "support",
                                "margin",
                                "contact_margin",
                                "counterflow",
                                "convergence",
                            )
                        ],
                    ]
                )
            result.append((p, x))
        self.history.append((ts, state, d["approaches"]))
        return result


def candidates(rows, tracks, strict):
    """Suppress stale IDs, queues, diverging arcs and competing explanations."""
    live = {t["id"]: t for t in tracks}
    choices = []
    for p, x, score in rows:
        ids = set(p["image_ids"])
        if len(ids) != 2 or not ids <= live.keys() or any(live[i].get("reacquired") for i in ids):
            continue
        h, sep, drop, closing, miss = x[:5]
        g = p["geometry"]
        hidden = len(p["bridged_ids"])
        if hidden > 1 or h < 2 + hidden or not g["crossing"] or g["size_ratio"] < 0.12:
            continue
        if (
            sep < 0.42
            or g["residual"] > 0.32
            or (g["persistence"] > 0 and g["drift"] > 0.08)
            or g["approach_s"] > 1.5
        ):
            continue
        if g["alignment"] < 0.64 or g["closing"] < 0.38 or drop < 0.08:
            continue
        if closing < 0.22 or miss > 1.3:
            continue
        if p["following"] and (g["miss_widths"] > 0.46 or g["alignment"] < 0.9 or drop < 0.14):
            continue
        if hidden and (g["residual"] > 0.20 or g["miss_widths"] > 0.42):
            continue
        if strict and (drop < 0.15 or miss > 1.12 or g["approach_s"] > 1.35 or closing < 0.35):
            continue
        q = score - 0.2 * hidden - 0.25 * g["miss_widths"]
        choices.append((p, q))
    for p, q in sorted(choices, key=lambda a: -a[1]):
        if any(
            other is not p
            and quality >= q - 0.30
            and (
                set(other["image_ids"]).intersection(p["image_ids"])
                or dist(other["point"], p["point"]) < 0.06
            )
            for other, quality in choices
        ):
            continue
        yield p, q


class Circulation:
    def __init__(self, force=False):
        import json
        from pathlib import Path

        self.force = force
        self.scene = Scene(Path(__file__).with_suffix(".npz"))
        self.model = json.loads(Path(__file__).with_name("interactions.json").read_text())
        self.last = None
        self.checked = None
        self.state = Interactions()
        self.recent = {}

    def step(self, image, ts, d, alerts, reset=False):
        from .participants import rank

        if reset or self.last is None or not 0 < ts - self.last <= 0.35:
            self.checked = None
            self.recent.clear()
            self.state = Interactions()
        if self.checked is None or ts - self.checked >= 2:
            value = self.scene.score(descriptor(image))
            self.margin = value if self.checked is None else (self.margin + value) / 2
            self.checked = ts
        self.last = ts
        strict = self.force or self.margin >= -0.32
        d.update(circulating=strict, circulation_margin=self.margin)
        rows = [(p, x, rank(self.model, x)) for p, x in self.state.step(ts, d)]
        return verify(d, alerts, rows, strict, self.recent, ts)


def contradicted(a, tracks, rows):
    # A lone projected near miss should not validate motion on one of the two vehicles.
    if a.get("source") != "localized_motion" or len(tracks) != 2 or len(rows) != 1:
        return False
    pair = rows[0][0]
    g = pair["geometry"]
    return (
        not pair["bridged_ids"]
        and not g["crossing"]
        and g["miss_widths"] > 1.2
        and g["residual"] < 0.15
        and pair["approach_history_s"] >= 0.35
        and dist(a["point"], pair["point"]) <= 0.09
    )


def verify(d, alerts, rows, strict, recent, ts):
    from .alerts import COLLISION

    tracks = d["image_tracks"]
    output = [
        a
        for a in alerts
        if a["kind"] != COLLISION or (not strict and not contradicted(a, tracks, rows))
    ]
    for key, (last, _, _) in list(recent.items()):
        if not 0 < ts - last <= 0.28 or any(t.get("reacquired") and t["id"] in key for t in tracks):
            del recent[key]
    used = {i for a in output for i in a.get("image_ids", ())}
    if d["camera_shift"] > 0.22:
        recent.clear()
        return output
    for p, q in candidates(rows, d["image_tracks"], strict):
        key = tuple(sorted(p["image_ids"]))
        previous = recent.get(key)
        if not p["bridged_ids"]:
            recent[key] = (ts, q, p["point"])
        repeated = (
            previous is not None
            and previous[1] >= (1.2 if strict else 0.65)
            and dist(previous[2], p["point"]) < 0.08
        )
        if used.intersection(p["image_ids"]):
            continue
        original = next(
            (
                a
                for a in alerts
                if a["kind"] == COLLISION and set(a.get("image_ids", ())) == set(p["image_ids"])
            ),
            None,
        )
        close = [
            a for a in output if a["kind"] == COLLISION and dist(a["point"], p["point"]) < 0.065
        ]
        if close:
            # Preserve the independently estimated contact location on attribution.
            if len(close) != 1 or close[0]["source"] != "localized_motion" or q < 0.35:
                continue
            original = close[0]
            output.remove(original)
        elif strict:
            if not repeated or q < 1.2:
                continue
        elif not repeated or q < (0.65 if p["following"] or p["bridged_ids"] else 1.05):
            continue
        event = dict(
            p,
            kind=COLLISION,
            source="image_pair",
            confirmed=True,
            horizon_s=1.5,
            pair_evidence=p["evidence"],
            pair_quality=q,
            interaction_margin=q,
            evidence=original["evidence"] if original else q,
            point=original["point"] if original else p["point"],
        )
        output.append(event)
        used.update(p["image_ids"])
    return output
