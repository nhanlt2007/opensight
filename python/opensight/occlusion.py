"""Short image-track gaps. Never feed reconstructed boxes to the metric filter."""

from math import hypot

from .participants import _overlap, _velocity
from .vision import Detection


class Bridge:
    """Keep an observed ID through a brief dropout using independent pixel support."""

    def __init__(self):
        self.extended = False
        self.occluded = False
        self.mask_occluders = False
        self.last = {}
        self.only_flow = {}
        self.previous = None
        self.time = None

    def extend(self, ts, gray, tracker, visible, rows):
        from .pipeline import propagate
        from .visibility import _duplicate

        h, w = gray.shape
        scale = (w, h, w, h)
        before, last = self.previous, self.time
        self.previous, self.time = gray, ts
        if before is None or before.shape != gray.shape or not 0 < ts - last <= 0.2:
            self.last.clear()
            self.only_flow.clear()
            before = None
        self.last = {i: b for i, b in self.last.items() if i in tracker.history}
        for i, j in visible.items():
            self.last[i] = rows[j]
        missing = {}
        for i, (name, score, *box) in self.last.items():
            q = tracker.history[i]
            if (
                i in visible
                or len(q) < 3
                or q[-1][0] - q[0][0] < 0.12
                or score < (0.08 if self.mask_occluders else 0.12)
            ):
                continue
            seen, x, y, a, b = q[-1]
            gap = ts - seen
            # Extra time requires long observed history and uninterrupted flow.
            limit = (
                (0.50 if self.occluded and len(q) >= 6 and score >= 0.35 else 0.40)
                if self.extended and len(q) >= 5 and i in self.only_flow and score >= 0.25
                else 0.28
            )
            if gap > limit or before is None:
                continue
            vx, vy = _velocity(q)
            u, v = x + vx * gap, y + vy * gap
            if not (a / 2 < u < 1 - a / 2 and b / 2 < v < 1 - b / 2):
                continue
            if last != seen and i not in self.only_flow:
                continue
            previous = self.only_flow.get(i, box)
            missing[i] = (
                name,
                score,
                tuple(c * s for c, s in zip(previous, scale)),
                u,
                v,
                a,
                b,
                gap,
            )
        self.only_flow = {}
        if not missing:
            return set()
        observed_count = len(rows)
        keys = list(missing)
        candidates = [Detection(*v[:3]) for v in missing.values()]
        options = {}
        if self.mask_occluders:
            options["occluders"] = [tuple(c * s for c, s in zip(row[2:], scale)) for row in rows]
        for index, observed in propagate(before, gray, candidates, indexed=True, **options):
            i = keys[index]
            label, score, box, u, v, a, b, gap = missing[i]
            l, t, r, d = (c / s for c, s in zip(observed.xyxy, scale))
            if hypot(((l + r) / 2 - u) / a, ((t + d) / 2 - v) / b) > 0.38:
                continue
            # Prefer the observed texture. Pull away from a nearby occluder's flow.
            cx = 0.7 * (l + r) / 2 + 0.3 * u
            cy = 0.7 * (t + d) / 2 + 0.3 * v
            coords = (cx - a / 2, cy - b / 2, cx + a / 2, cy + b / 2)
            if min(coords) < 0 or max(coords) > 1 or any(_duplicate(coords, r[2:]) for r in rows):
                continue
            if gap > 0.28:
                # Never extend a projection after it leaves the occluder or drifts.
                residual = hypot(((l + r) / 2 - u) / a, ((t + d) / 2 - v) / b)
                if gap > 0.40 and (
                    residual > 0.14
                    or not any(
                        0.16 < _overlap(coords, row[2:]) < 0.58 for row in rows[:observed_count]
                    )
                ):
                    continue
                if residual > 0.22 or not any(
                    0.10 < _overlap(coords, row[2:]) < 0.68 for row in rows[:observed_count]
                ):
                    continue
            if gap > 0.16 and not any(
                _overlap(coords, row[2:]) > 0.04 for row in rows[:observed_count]
            ):
                continue
            self.only_flow[i] = coords
            visible[i] = len(rows)
            rows.append((label, score * (1 - gap), *coords))
        return set(self.only_flow)


def adjust_pairs(details, samples, shift):
    """Reward converging nonparallel paths only with independent motion evidence."""
    from math import dist

    for p in details["image_pairs"]:
        g = p["geometry"]
        support = max(
            (s["support"] for s in samples if dist(s["point"], p["point"]) <= 0.075), default=-10
        )
        opposed = p["slower_speed"] > 0.4 and p["heading_cosine"] < 0.6
        strong = (
            opposed
            and g["closing"] >= 1.45
            and g["alignment"] > 0.8
            and g["miss_widths"] <= 0.78
            and g["size_ratio"] > 0.14
            and g["residual"] < 0.42
            and g["persistence"] >= 0.08
            and g["drift"] < 0.055
            and g["approach_s"] < 1.25
        )
        p["cross_traffic"] = strong and support > -0.8
        if p["cross_traffic"] and shift < 0.22:
            p["evidence"] += 0.8
        if p["bridged_ids"]:
            p["evidence"] -= 0.35
    details["image_pairs"] = [
        p
        for p in details["image_pairs"]
        if len(p["bridged_ids"]) < 2
        and (not p["bridged_ids"] or p["geometry"]["persistence"] >= 0.08)
    ]


def motion_adjustment(sample, shift, view_adjustment):
    """Only discount missing counterflow for repeated, high-margin local motion."""
    if not sample["prior"]:
        return 0.0
    if shift > 0.16:
        return -0.65
    if sample["background_penalty"] > 0:
        return 0.0
    if sample["margin"] >= 1.35 and sample["support"] >= 1.75 and shift <= 0.1:
        return 1.65 * max(0, 1 - sample["counterflow"]) + 0.6 * min(2.0, max(0, view_adjustment))
    if sample["counterflow"] >= 1 and shift <= 0.14:
        return 0.45
    return 0.0
