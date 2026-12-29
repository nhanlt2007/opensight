"""Extra observations for small objects and short interruptions on fixed cameras."""

from math import hypot

from .participants import VEHICLES, _overlap
from .vision import Detection


def _duplicate(a, b):
    """Reject a repeat measurement, allowing a partial body behind a larger box."""
    x, y, r, d = a
    u, v, s, t = b
    overlap = _overlap(a, b)
    if overlap < 0.48:
        return False
    return (
        overlap > 0.88
        or hypot(
            (x + r - u - s) / max(1e-6, r - x + s - u), (y + d - v - t) / max(1e-6, d - y + t - v)
        )
        < 0.42
    )


def _target(rows, peaks):
    vehicles = [row for row in rows if row[0] in VEHICLES]
    # Prefer converging traffic but also scan the horizon before the motion
    # network has accumulated a full history. Use the densest small-box cluster.
    choices = []
    for p in peaks:
        if p["logit"] < -0.25:
            continue
        x, y = p["point"]
        large = sum(
            l - 0.04 < x < r + 0.04 and t - 0.04 < y < b + 0.04 and min(r - l, b - t) > 0.055
            for _, _, l, t, r, b in vehicles
        )
        if large >= 2:
            continue
        choices.append(
            (
                p["score"] + 0.25 * p.get("convergence", 0.0) + 0.13 * p.get("braking_rank", 0.0),
                x,
                y,
            )
        )
    if choices:
        _, x, y = max(choices)
        return x, y
    small = [
        ((l + r) / 2, (t + b) / 2) for _, _, l, t, r, b in vehicles if b - t < 0.12 and r - l < 0.11
    ]
    if not small:
        return 0.5, 0.42

    def cluster(pt):
        return sum(abs(x - pt[0]) < 0.16 and abs(y - pt[1]) < 0.12 for x, y in small)

    x, y = max(small, key=cluster)
    return x, max(0.14, y - 0.045)


class Detail:
    """One local detection budget, with checked flow between updates."""

    partial = False

    def __init__(self, detector):
        self.detector = detector
        self.previous = None
        self.last = None
        self.count = 0
        self.extra = []

    def step(self, ts, image, boxes, peaks, gray):
        from .pipeline import propagate

        h, w = gray.shape
        rows = [(d.label, d.score, *[a / b for a, b in zip(d.xyxy, (w, h, w, h))]) for d in boxes]
        if self.last is not None and (
            ts <= self.last or ts - self.last > 0.4 or self.previous.shape != gray.shape
        ):
            self.extra = []
            self.last = None
        due = self.last is None or ts - self.last >= (0.22 if peaks else 0.32)
        if due and min(h, w) >= 160:
            x, y = _target(rows, peaks)
            width, height = round(0.34 * w), round(0.34 * h)
            left = round(min(w - width, max(0, x * w - width * 0.5)))
            top = round(min(h - height, max(0, y * h - height * 0.5)))
            crop = image[top : top + height, left : left + width]
            detect = getattr(self.detector, "detail", self.detector)
            if self.partial:
                detect = getattr(self.detector, "partial", detect)
            found = []
            for d in detect(crop):
                l, t, r, b = d.xyxy
                if d.label not in VEHICLES or min(l, t, width - r, height - b) <= 1:
                    continue
                if min(r - l, b - t) < 4:
                    continue
                found.append(Detection(d.label, d.score, (l + left, t + top, r + left, b + top)))
            self.extra = found
            self.last = ts
            self.count += 1
        elif self.extra:
            self.extra = propagate(self.previous, gray, self.extra)
        self.previous = gray
        retained = []
        for box in self.extra:
            coords = tuple(v / s for v, s in zip(box.xyxy, (w, h, w, h)))
            if any(_duplicate(coords, row[2:]) for row in rows):
                continue
            rows.append((box.label, box.score, *coords))
            retained.append(box)
        self.extra = retained
        return rows


def signatures(rows, image):
    """Sample the inner body at nine locations. Use color only as a tie breaker."""
    h, w = image.shape[:2]
    result = {}
    for j, (name, _, l, t, r, b) in enumerate(rows):
        if name not in VEHICLES:
            continue
        x = max(0, min(w - 1, round(w * (l + r) * 0.5)))
        y = max(0, min(h - 1, round(h * (t + b) * 0.5)))
        a = min(x, w - 1 - x, round(w * (r - l) * 0.2))
        c = min(y, h - 1 - y, round(h * (b - t) * 0.2))
        patch = image[y - c : y + c + 1 : max(c, 1), x - a : x + a + 1 : max(a, 1)]
        result[j] = tuple(map(float, patch.mean((0, 1))))
    return result


class PartialDetail(Detail):
    """Reuse the one-crop budget to look for partially visible vehicles."""

    partial = True
