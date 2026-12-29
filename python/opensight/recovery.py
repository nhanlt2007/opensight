"""Causal pair and evasive-motion evidence for circulating traffic."""

from collections import deque
from math import dist, hypot

from .participants import _overlap


def center(box):
    x, y, r, b = box
    return ((x + r) / 2, (y + b) / 2)


def motion(ts, track, past):
    """Recent and preceding velocities measured on actual, unbridged boxes."""
    box = track["box"]
    mid = center(box)
    if track.get("reacquired") or len(past) < 2:
        return None
    start, first = past[0]
    i = max(range(1, len(past)), key=lambda k: -abs(ts - past[k][0] - 0.32))
    pivot, second = past[i]
    if ts - pivot < 0.04 or pivot - start < 0.04 or ts - start < 0.18 or ts - past[-1][0] > 0.32:
        return None
    a, b = center(first), center(second)
    vx, vy = [(p - q) / (ts - pivot) for p, q in zip(mid, b)]
    ux, uy = [(p - q) / (pivot - start) for p, q in zip(b, a)]
    width, height = box[2] - box[0], box[3] - box[1]
    norm = max(0.012, hypot(width, height))
    now, prior = hypot(vx, vy) / norm, hypot(ux, uy) / norm
    turn = abs(ux * vy - uy * vx) / (norm * norm * max(0.1, prior))
    # Fit approach speed and deceleration using the same scale across both windows.
    return (mid, vx, vy, width, height, now, prior, turn, ux, uy)


def relative(a, b):
    (x, y), vx, vy, w, h, sa, pa, ta, _, _ = a
    (u, v), wx, wy, l, r, sb, pb, tb, _, _ = b
    sx, sy = max(0.008, (w + l) / 2), max(0.008, (h + r) / 2)
    dx, dy = (u - x) / sx, (v - y) / sy
    ax, ay = (vx - wx) / sx, (vy - wy) / sy
    sep = hypot(dx, dy)
    if not 0.35 < sep < 4.8:
        return None
    approach = (dx * ax + dy * ay) / sep
    t = min(1.5, max(0, approach * sep / max(0.01, ax * ax + ay * ay)))
    miss = hypot(dx - ax * t, dy - ay * t)
    cosine = (vx * wx + vy * wy) / max(1e-7, hypot(vx, vy) * hypot(wx, wy))
    ratio = min(w * h, l * r) / max(0.00001, w * h, l * r)
    if ratio < 0.09 or max(sa, sb, pa, pb) < 0.16:
        return None
    if approach < 0.10 and sep > 1.6 or miss > 2.0:
        return None
    horizon = min(0.7, 0.6 * t)
    point = ((x + u + (vx + wx) * horizon) / 2, (y + v + (vy + wy) * horizon) / 2)
    if not all(0 < z < 1 for z in point):
        return None
    return point, [
        sep,
        approach,
        t,
        miss,
        cosine,
        ratio,
        abs(dx),
        abs(dy),
        abs(ax),
        abs(ay),
        max(sa, sb),
        min(sa, sb),
        max(pa, pb),
        min(pa, pb),
        max(pa - sa, pb - sb),
        min(pa - sa, pb - sb),
        max(ta, tb),
        min(ta, tb),
        sx,
        sy,
    ]


class Paths:
    def __init__(self):
        self.frames = deque(maxlen=14)
        self.pairs = deque(maxlen=7)

    def step(self, ts, d):
        if self.frames and not 0 < ts - self.frames[-1][0] <= 0.35:
            self.frames.clear()
            self.pairs.clear()
        while self.frames and ts - self.frames[0][0] > 1.25:
            self.frames.popleft()
        while self.pairs and ts - self.pairs[0][0] > 0.6:
            self.pairs.popleft()
        tracks = d["image_tracks"]
        now = {
            tr["id"]: tr["box"]
            for tr in tracks
            if not tr.get("bridged") and not tr.get("reacquired")
        }
        active = []
        for tr in tracks[:24]:
            k = tr["id"]
            past = [(t, boxes[k]) for t, boxes, _ in self.frames if k in boxes]
            m = motion(ts, tr, past)
            if m:
                active.append((tr, m))
        self.frames.append((ts, now, d["approaches"]))
        known = {tuple(sorted(p["image_ids"])): p for p in d["image_pairs"]}
        rows = []
        state = {}
        for i, (a, va) in enumerate(active):
            for b, vb in active[:i]:
                hidden = tuple(t["id"] for t in (a, b) if t.get("bridged"))
                if len(hidden) > 1:
                    continue
                result = relative(va, vb)
                if not result:
                    continue
                point, x = result
                ids = (a["id"], b["id"])
                key = tuple(sorted(ids))
                p = known.get(key)
                if p and dist(point, p["point"]) < 0.10:
                    point = p["point"]
                overlap = _overlap(a["box"], b["box"])
                if overlap > 0.86:
                    continue
                hist = [r[key] for _, r in self.pairs if key in r]
                if hidden and len(hist) < 2:
                    continue
                if not hidden:
                    state[key] = (x[0], x[1], point)
                drop = hist[0][0] - x[0] if hist else 0.0
                x.extend(
                    [
                        overlap,
                        len(hist),
                        drop,
                        max((s[1] for s in hist), default=0),
                        dist(hist[0][2], point) if hist else 0.25,
                    ]
                )
                x.extend(
                    [
                        p["evidence"],
                        p["contact_margin"],
                        p["geometry"]["miss_widths"],
                        p["geometry"]["alignment"],
                        p["geometry"]["persistence"],
                    ]
                    if p
                    else [-5, -5, 2, 0, 0]
                )
                samples = [
                    s
                    for t, _, ss in self.frames
                    if ts - t <= 0.5
                    for s in ss
                    if dist(s["point"], point) < 0.10
                ]
                x.extend(
                    [
                        len(samples),
                        *[
                            max((s[k] for s in samples), default=-5)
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
                x.extend([d["camera_shift"], d["background_activity"], len(tracks), *point])
                # Project the incoming course before evasive steering.
                (mx, my), *_, ux, uy = va
                (nx, ny), *_, wx, wy = vb
                sx, sy = x[18:20]
                dx, dy = (nx - mx) / sx, (ny - my) / sy
                dvx, dvy = (ux - wx) / sx, (uy - wy) / sy
                speed = hypot(dvx, dvy)
                closing = (dvx * dx + dvy * dy) / x[0]
                old_miss = abs(dx * dvy - dy * dvx) / max(0.05, speed)
                da, db = (ux * dx / sx + uy * dy / sy) / x[0], (-wx * dx / sx - wy * dy / sy) / x[0]
                front, back = (va, vb) if da < db else (vb, va)
                distances = []
                for old, boxes, _ in self.frames:
                    if all(k in boxes for k in ids):
                        u, v = center(boxes[ids[0]])
                        xx, yy = center(boxes[ids[1]])
                        distances.append((ts - old, hypot((u - xx) / sx, (v - yy) / sy)))
                gaps = [g - x[0] for _, g in distances]
                rates = [(g - x[0]) / age for age, g in distances if age >= 0.18]
                x.extend(
                    [
                        closing,
                        old_miss,
                        speed,
                        closing - x[1],
                        max(da, db),
                        min(da, db),
                        front[6] - front[5],
                        back[6] - back[5],
                        max(gaps, default=0),
                        min(gaps, default=0),
                        max(rates, default=0),
                        min(rates, default=0),
                        sum(rates) / max(len(rates), 1),
                        len(rates),
                    ]
                )
                rows.append(
                    (
                        {
                            "image_ids": ids,
                            "participant_boxes": [a["box"], b["box"]],
                            "bridged_ids": hidden,
                            "point": point,
                        },
                        x,
                    )
                )
        self.pairs.append((ts, state))
        return rows


def local_rows(ts, d, history):
    """Fallback evidence when segmentation cannot separate both participants."""
    boxes = [t["box"] for t in d["image_tracks"] if not t.get("bridged")]
    for s in d["approaches"]:
        point = s["point"]
        nearby = sorted(
            (dist(point, center(box)), box[2] - box[0], box[3] - box[1]) for box in boxes
        )
        if not nearby or nearby[0][0] > 0.18:
            continue
        values = [*point, d["camera_shift"], d["background_activity"], len(boxes)]
        for a, b, c in (nearby + [(1, 0, 0)] * 2)[:2]:
            values.extend([a, b, c])
        fields = ("margin", "support", "convergence", "counterflow", "contact_margin")
        values.extend(s[k] for k in fields)
        for age in (0.25, 0.7):
            old = [
                r
                for t, _, rr in history
                if 0 < ts - t <= age
                for r in rr
                if dist(r["point"], point) < 0.1
            ]
            values.append(len(old))
            for k in fields:
                v = [r[k] for r in old]
                values.extend([max(v, default=-5), min(v, default=-5), sum(v) / max(1, len(v))])
        yield s, values


def rear_approach(x):
    """Require a preceding closure and near longitudinal alignment."""
    sep, closing, _, miss, cosine = x[:5]
    following = cosine > 0.88 or x[11] < 0.18
    return (
        following
        and 0.45 < sep < 1.65
        and closing > 1.15
        and miss < 0.35
        and x[5] > 0.22
        and x[49] > 0.45
        and x[53] > 0.8
        and x[54] >= 2
        and x[20] < 0.72
    )


def select_pair(scored, circulating, offset=0.0):
    choices = []
    for p, x, score in scored:
        if len(set(p["image_ids"])) != 2 or len(p["bridged_ids"]) > 1:
            continue
        if max(x[1], x[41], x[51]) <= 0.18:
            continue
        rear = rear_approach(x)
        if not circulating and not rear:
            continue
        # Pair geometry and local motion must agree before extending an occlusion.
        if p["bridged_ids"] and (x[21] < 2 or x[24] > 0.09 or x[22] < 0.08):
            continue
        quality = score + 0.22 * rear - 0.18 * bool(p["bridged_ids"])
        choices.append((quality, p, rear))
    if not choices:
        return None
    quality, p, rear = max(choices, key=lambda a: a[0])
    if quality < (1.1 if circulating else 2.1) + offset:
        return None
    for other, q, _ in choices:
        if (
            q is not p
            and other >= quality - 0.15
            and (set(q["image_ids"]) & set(p["image_ids"]) or dist(p["point"], q["point"]) < 0.065)
        ):
            return None
    return quality, p, rear


class Recovery:
    def __init__(self):
        import json
        from pathlib import Path

        self.model, self.local = json.loads(Path(__file__).with_suffix(".json").read_text())
        self.paths = Paths()

    def step(self, ts, d, alerts, threshold, reset=False):
        from .alerts import COLLISION

        if reset:
            self.paths = Paths()
        rows = self.paths.step(ts, d)
        circulating = d["circulating"]
        if d["camera_shift"] > 0.22:
            return alerts
        offset = max(0.0, threshold - 1.5)
        best, choices = self.candidates(ts, d, rows, offset)
        existing = [a for a in alerts if a["kind"] == COLLISION]
        if best:
            quality, p, rear = best
            if any(set(a.get("image_ids", ())) & set(p["image_ids"]) for a in existing):
                return alerts
            close = [a for a in existing if dist(a["point"], p["point"]) < 0.065]
            if close and (len(close) > 1 or close[0].get("source") != "localized_motion"):
                return alerts
            if close:
                p = dict(p, point=close[0]["point"])
                alerts = [a for a in alerts if a is not close[0]]
            return [
                *alerts,
                dict(
                    p,
                    kind=COLLISION,
                    source="image_pair",
                    ids=(),
                    confirmed=True,
                    horizon_s=1.5,
                    pair_quality=quality,
                    pair_evidence=quality,
                    evidence=quality,
                    recovered=True,
                    rear_approach=rear,
                ),
            ]
        if not circulating or existing:
            return alerts
        # A localized warning never borrows the nearest vehicle IDs.
        if choices:
            quality, s = max(choices, key=lambda a: a[0])
            if quality >= 1.4 + offset:
                return [
                    *alerts,
                    {
                        "kind": COLLISION,
                        "source": "localized_motion",
                        "point": s["point"],
                        "ids": (),
                        "evidence": quality,
                        "horizon_s": 1.5,
                        "recovered": True,
                    },
                ]
        return alerts

    def candidates(self, ts, d, rows, offset):
        from .participants import rank

        circulating = d["circulating"]
        scored = [(p, x, rank(self.model, x)) for p, x in rows if circulating or rear_approach(x)]
        best = select_pair(scored, circulating, offset)
        if best or not circulating:
            return best, []
        return None, [
            (rank(self.local, x), s)
            for s, x in local_rows(ts, d, self.paths.frames)
            if x[16] and max(s["support"], s["contact_margin"]) > 0
        ]
