"""Track vehicles in the image even when the road fit drops out.

Image IDs live in their own namespace. Only a current detection link can
connect a visual trajectory to a metric track.
"""

from collections import deque
from itertools import combinations
from math import dist, hypot

VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}
EPS = 1e-6


def _velocity(q):
    t, x, y, _w, _h = q[-1]
    start, u, v, _a, _b = q[0]
    dt = t - start
    if dt <= 0:
        return 0.0, 0.0
    return (x - u) / dt, (y - v) / dt


class ImageTracks:
    def __init__(self, recover=False):
        self.recover = recover
        self.direction_aware = False
        self.resolve_overlap = False
        self.colors = {}
        self.reacquired = set()
        self.next_id = 1
        self.history = {}
        self.last = None

    def update(self, ts, boxes, colors=None):
        """Input rows are label, confidence, left, top, right, bottom in [0,1]."""
        if self.last is not None and not 0 < ts - self.last <= 0.35:
            self.history.clear()
        self.last = ts
        self.reacquired.clear()
        self.history = {
            k: q
            for k, q in self.history.items()
            if ts - q[-1][0] <= (0.52 if self.recover and len(q) >= 3 else 0.3)
        }
        self.colors = {k: v for k, v in self.colors.items() if k in self.history}
        colors = colors or {}
        seen = []
        for j, (name, conf, l, t, r, b) in enumerate(boxes):
            if name in VEHICLES and r > l and b > t:
                seen.append((j, conf, (ts, (l + r) * 0.5, (t + b) * 0.5, r - l, b - t)))
        # Gate normalized center residual and area change before one-to-one assignment.
        costs = []
        for k, q in self.history.items():
            start, x, y, w, h = q[-1]
            vx, vy = _velocity(q)
            dt = ts - start
            x += vx * dt
            y += vy * dt
            for j, _, (_, u, v, a, b) in seen:
                if abs(x - u) > 0.8 * max(w, a) or abs(y - v) > 0.8 * max(h, b):
                    continue
                mismatch = abs(a - w) / (a + w) + abs(b - h) / (b + h)
                if mismatch > 0.65:
                    continue
                err = hypot(2 * (x - u) / (a + w), 2 * (y - v) / (b + h))
                cost = err + 0.45 * mismatch + 0.4 * dt
                if self.recover:
                    # Reconnect across a gap only with a plausible appearance.
                    if dt > 0.3 and (j not in colors or k not in self.colors):
                        continue
                    if j in colors and k in self.colors:
                        difference = dist(self.colors[k], colors[j]) / 442.0
                        if dt > 0.3 and (difference > 0.23 or err > 0.55 or mismatch > 0.4):
                            continue
                        cost += 0.35 * difference
                    # A newly visible box behind the expected path can belong
                    # to a different car. Penalize direction reversal across a gap.
                    if self.direction_aware and dt > 0.10 and len(q) >= 3:
                        dx, dy = (u - q[-1][1]) / w, (v - q[-1][2]) / h
                        a1, b1 = vx * dt / w, vy * dt / h
                        speed = hypot(a1, b1)
                        if speed > 0.10:
                            backwards = -(a1 * dx + b1 * dy) / speed
                            if backwards > 0.12:
                                cost += min(0.55, backwards)
                    if dt > 0.14 and err < 0.55:
                        cost -= 0.15
                if cost < (0.98 if self.recover else 0.85):
                    costs.append((cost, k, j))
        used = set()
        match = {}
        for _, k, j in sorted(costs):
            if j in match or k in used:
                continue
            match[j] = k
            used.add(k)
        if self.resolve_overlap and len(costs) > len(match):
            from .junction import resolve_overlap

            resolve_overlap(match, costs, seen, self.history)
        visible = {}
        for j, conf, sample in seen:
            k = match.get(j)
            if k is None:
                k = self.next_id
                self.next_id += 1
                self.history[k] = deque(maxlen=64)
            q = self.history[k]
            if self.recover and q and ts - q[-1][0] > 0.15:
                self.reacquired.add(k)
            if j in colors:
                self.colors[k] = colors[j]
            q.append(sample)
            while len(q) > 1 and ts - q[0][0] > 0.55:
                q.popleft()
            visible[k] = j
        return visible


def _candidate(a, b, boxes, peaks):
    i, j, qa = a
    k, m, qb = b
    ta, x, y, w, h = qa[-1]
    _, u, v, l, r = qb[-1]
    sx, sy = (w + l) * 0.5, (h + r) * 0.5
    dx, dy = (u - x) / sx, (v - y) / sy
    if abs(dx) > 7 or abs(dy) > 7:
        return None
    vx, vy = _velocity(qa)
    wx, wy = _velocity(qb)
    dvx, dvy = (wx - vx) / sx, (wy - vy) / sy
    sep = hypot(dx, dy)
    dot = -(dx * dvx + dy * dvy)
    speed = hypot(dvx, dvy)
    if sep < 0.4 or dot < 0.12 or speed < 0.2:
        return None
    eta = dot / (speed * speed)
    if eta > 2.6:
        return None
    d = min(eta, 1.5)
    miss = hypot(dx + d * dvx, dy + d * dvy)
    if miss > 1.6:
        return None
    # First intersection of swept image boxes, using inner 80% footprints.
    enter, leave = 0.0, 1.5
    for delta, vel in ((dx, dvx), (dy, dvy)):
        if abs(vel) < EPS:
            if abs(delta) > 0.8:
                leave = -1.0
        else:
            t1, t2 = (-0.8 - delta) / vel, (0.8 - delta) / vel
            enter = max(enter, min(t1, t2))
            leave = min(leave, max(t1, t2))
    cross = enter <= leave
    # Blend first contact and closest approach to reduce perspective bias.
    tau = min(1.2, 0.65 * enter + 0.35 * d if cross else 0.6 * d)
    point = (
        (l * (x + vx * tau) + w * (u + wx * tau)) / (l + w),
        (r * (y + vy * tau) + h * (v + wy * tau)) / (r + h),
    )
    if not all(0 <= val <= 1 for val in point):
        return None
    va, vb = hypot(vx / sx, vy / sy), hypot(wx / sx, wy / sy)
    cos = (vx * wx / (sx * sx) + vy * wy / (sy * sy)) / max(EPS, va * vb)
    close = dot / sep

    def consistency(q):
        t0, x0, y0, _, _ = q[0]
        t1, x1, y1, _, _ = q[-1]
        ti, xi, yi, _, _ = q[len(q) // 2]
        f = (ti - t0) / (t1 - t0)
        return hypot((xi - x0 - f * (x1 - x0)) / sx, (yi - y0 - f * (y1 - y0)) / sy)

    err1, err2 = consistency(qa), consistency(qb)
    conf = [boxes[h][1] for h in (j, m)]
    size_ratio = min(w * h, l * r) / max(w * h, l * r)
    # Select corroborating image evidence in the neighborhood of contact.
    nearest = min(peaks, key=lambda a: dist(a["point"], point), default=None)
    error = dist(nearest["point"], point) if nearest else 1.0
    if error > min(0.13, 0.04 + 0.8 * hypot(sx, sy)):
        nearest = None
    support = nearest or {}
    feat = [
        sep,
        abs(dx),
        abs(dy),
        speed,
        close,
        close / speed,
        miss,
        min(eta, 2.0),
        float(cross),
        tau,
        max(va, vb),
        min(va, vb),
        cos,
        abs(va - vb),
        size_ratio,
        min(conf),
        max(conf),
        min(ta - qa[0][0], ta - qb[0][0]),
        max(err1, err2),
        min(err1, err2),
        sx,
        sy,
        min(error, 0.2),
        support.get("score", -3.0),
        support.get("convergence", 0.0),
        support.get("braking_rank", -6.0),
        support.get("braking_rank_prior", -6.0),
        support.get("logit", -3.0),
        sum(row[0] in VEHICLES for row in boxes),
    ]
    return {"image_ids": (i, k), "point": point, "features": feat, "peak": nearest}


def proposals(tracker, visible, boxes, peaks, projected=None):
    def stable(q):
        return len(q) >= 3 and q[-1][0] - q[0][0] >= 0.14

    active = []
    for i, j in visible.items():
        q = tracker.history[i]
        if not stable(q):
            continue
        if projected and i in projected:
            l, t, r, b = boxes[j][2:]
            q = deque(q)
            q.append((tracker.last, (l + r) / 2, (t + b) / 2, r - l, b - t))
        active.append((i, j, q))
    active.sort(key=lambda a: -boxes[a[1]][1])
    return [p for a, b in combinations(active[:32], 2) if (p := _candidate(a, b, boxes, peaks))]


def _overlap(a, b):
    l, t, r, d = a
    x, y, u, v = b
    area = max(0, min(r, u) - max(l, x)) * max(0, min(d, v) - max(t, y))
    return area / max(EPS, min((r - l) * (d - t), (u - x) * (v - y)))


class Focus:
    """Refine a sparse motion neighborhood. Never alter the metric input stream."""

    def __init__(self, detector):
        self.detector = detector
        self.last = None
        self.extra = []
        self.previous = None
        self.count = 0

    def step(self, ts, image, boxes, peaks, gray):
        from .pipeline import propagate
        from .vision import Detection

        h, w = image.shape[:2]
        if self.last is not None and (
            ts <= self.last or ts - self.last > 0.32 or self.previous.shape != gray.shape
        ):
            self.extra = []
            self.last = None
        current = [
            (d.label, d.score, *[v / s for v, s in zip(d.xyxy, (w, h, w, h))]) for d in boxes
        ]
        if peaks and (self.last is None or ts - self.last >= 0.18):
            for peak in sorted(peaks, key=lambda p: -p["score"]):
                if peak["logit"] < -0.25:
                    continue
                x, y = peak["point"]
                near = sum(
                    l - 0.085 < x < r + 0.085 and t - 0.085 < y < b + 0.085
                    for name, _, l, t, r, b in current
                    if name in VEHICLES
                )
                if near >= 2:
                    continue
                width, height = round(0.45 * w), round(0.45 * h)
                if min(width, height) < 48:
                    break
                left = round(min(w - width, max(0, x * w - width * 0.5)))
                top = round(min(h - height, max(0, y * h - height * 0.5)))
                self.extra = []
                for d in self.detector(image[top : top + height, left : left + width]):
                    l, t, r, b = d.xyxy
                    if d.label in VEHICLES and min(l, t, width - r, height - b) > 1:
                        self.extra.append(
                            Detection(d.label, d.score, (l + left, t + top, r + left, b + top))
                        )
                self.count += 1
                self.last = ts
                break
        if self.extra and ts != self.last:
            self.extra = propagate(self.previous, gray, self.extra)
        self.previous = gray
        for box in self.extra:
            coords = tuple(v / s for v, s in zip(box.xyxy, (w, h, w, h)))
            if not any(_overlap(coords, row[2:]) > 0.48 for row in current):
                current.append((box.label, box.score, *coords))
        return current


class PairHistory:
    def __init__(self):
        self.history = {}

    def extend(self, ts, items):
        self.history = {k: q for k, q in self.history.items() if 0 < ts - q[-1][0] <= 0.35}
        for item in items:
            key = tuple(sorted(item["image_ids"]))
            q = self.history.setdefault(key, deque(maxlen=6))
            row = item["features"]
            while q and ts - q[0][0] > 0.55:
                q.popleft()
            prev = [f for _, _, f in q]
            row.extend(
                [
                    len(q),
                    ts - q[0][0] if q else 0.0,
                    min((dist(p, item["point"]) for _, p, _ in q), default=0.25),
                    max((r[4] for r in prev), default=0.0),
                    prev[0][0] - row[0] if prev else 0.0,
                    max((r[23] for r in prev), default=-3.0),
                    max((r[25] for r in prev), default=-6.0),
                ]
            )
            q.append((ts, item["point"], row))


def rank(model, values):
    score = model["bias"]
    for tree in model["trees"]:
        i = 0
        while True:
            col, threshold, left, right, leaf = tree[i]
            if left < 0:
                score += leaf
                break
            i = left if values[col] <= threshold else right
    return score


def confirmed(features, score, threshold):
    """Require a swept contact with local motion support. Score is a logit."""
    close_pass = features[6] <= 0.32 and features[14] >= 0.35 and features[30] >= 0.18
    return bool(
        features[8]
        and features[23] >= threshold / 6
        and score >= 1.0
        and (close_pass or score >= 3.0)
    )


class Participants:
    """Frame-local links to metric IDs. Retain image histories across plane refits."""

    def __init__(self, detector, *, enhanced=False, joint=False, bridge=False):
        import json

        from .occlusion import Bridge
        from .visibility import Detail, PartialDetail

        self.weak = []
        self.supported = []
        self.check_appearance = False
        self.continuity = False
        self.patch_bridge = None
        self.bridge = Bridge() if bridge else None
        self.joint = joint
        self.enhanced = enhanced
        self.focus_type = PartialDetail if bridge else Detail if enhanced else Focus
        from pathlib import Path

        self.model = json.loads(Path(__file__).with_name("pair.json").read_text())
        self.focus = self.focus_type(detector)
        self.tracks = ImageTracks(recover=enhanced)
        self.memory = PairHistory()

    def step(self, ts, image, gray, boxes, live, peaks, due, threshold):
        from .alerts import COLLISION

        last = self.tracks.last
        if last is not None and (
            not 0 < ts - last <= 0.35 or self.focus.previous.shape != gray.shape
        ):
            self.focus = self.focus_type(self.focus.detector)
            self.tracks.history.clear()
            self.memory = PairHistory()
        count = self.focus.count
        rows = self.focus.step(ts, image, boxes, peaks, gray)
        from .visibility import signatures

        if self.supported:
            from .visibility import _duplicate

            h, w = gray.shape
            for d in self.supported:
                box = tuple(v / a for v, a in zip(d.xyxy, (w, h, w, h)))
                if not any(_duplicate(box, row[2:]) for row in rows):
                    rows.append((d.label, d.score, *box))
        visible = self.tracks.update(ts, rows, signatures(rows, image) if self.enhanced else None)
        projected = (
            self.bridge.extend(ts, gray, self.tracks, visible, rows) if self.bridge else set()
        )
        if self.weak:
            from .anticipation import reconnect

            projected.update(
                reconnect(
                    ts,
                    self.weak,
                    gray.shape,
                    self.tracks,
                    visible,
                    rows,
                    image if self.check_appearance else None,
                )
            )
        metric = {index: k for k, index in live.items()}
        tracks = [
            {"id": k, "box": rows[j][2:], "metric_id": metric.get(j), "focused": j >= len(boxes)}
            for k, j in visible.items()
        ]
        if self.enhanced:
            for track in tracks:
                if self.bridge:
                    track["bridged"] = track["id"] in projected
                track["reacquired"] = track["id"] in self.tracks.reacquired
        candidates = proposals(self.tracks, visible, rows, peaks, projected) if due else []
        if due:
            self.memory.extend(ts, candidates)
        ranked = []
        for item in candidates:
            ids = item["image_ids"]
            indices = [visible[k] for k in ids]
            links = tuple(metric[j] for j in indices if j in metric)
            f = item["features"]
            score = rank(self.model, f)
            ranked.append(
                {
                    "image_ids": ids,
                    "ids": links if len(links) == 2 else (),
                    "point": item["point"],
                    "participant_boxes": [rows[j][2:] for j in indices],
                    "evidence": score,
                    "confirmed": confirmed(f, score, threshold),
                }
            )
            if self.bridge:
                ranked[-1]["bridged_ids"] = tuple(i for i in ids if i in projected)
                ranked[-1]["heading_cosine"] = f[12]
                ranked[-1]["slower_speed"] = f[11]
                ranked[-1]["approach_history_s"] = f[17]
            if self.joint:
                from .encounter import describe

                ranked[-1]["geometry"] = describe(f)
            if self.enhanced:
                ranked[-1]["consistent"] = bool(
                    f[8]
                    and f[6] <= 0.45
                    and f[30] >= 0.15
                    and f[31] < 0.045
                    and f[23] >= threshold / 6
                )
        ranked.sort(key=lambda a: -a["evidence"])
        top = ranked[: 8 if self.joint else 3]
        event = next(
            (
                dict(a, kind=COLLISION, source="image_pair", horizon_s=1.3)
                for a in top
                if a["confirmed"]
            ),
            None,
        )
        if self.continuity:
            from .continuity import retain

            self.inferred = retain(ts, self.tracks, visible, rows, projected, self.bridge.last)
            if self.patch_bridge is not None:
                self.patch_bridge.update(
                    ts, gray, self.tracks, visible, rows, projected, self.inferred
                )
        return {
            "image_tracks": tracks,
            "image_pairs": top,
            "focus_pass": self.focus.count != count,
        }, event


def draw_pair(view, event, dx, dy, width, height):
    import cv2

    color = (85, 60, 255)
    for k, box in zip(event.get("image_ids", ()), event.get("participant_boxes", ())):
        x, y, u, v = box
        start = (dx + round(x * width), dy + round(y * height))
        cv2.rectangle(view, start, (dx + round(u * width), dy + round(v * height)), color, 2)
        suffix = "~" if k in event.get("bridged_ids", ()) else ""
        cv2.putText(
            view, f"I{k}{suffix}", (start[0], max(14, start[1] - 3)), 0, 0.5, color, 2, cv2.LINE_AA
        )
