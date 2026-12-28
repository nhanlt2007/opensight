"""Ground three language intents in measurable trajectory predicates."""

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from math import hypot, isfinite

COLLISION = "imminent collision"
REVERSE = "wrong-way vehicle"
DWELL = "loitering"
INTENTS = (COLLISION, REVERSE, DWELL)


def resolve(prompts, matcher=None):
    """Recognize literal intents offline. Compare paraphrases with MobileCLIP text embeddings."""
    keys = [p.strip().lower() for p in prompts]
    unknown = [p for p in keys if p not in INTENTS]
    if not unknown:
        return set(keys)
    if not all(keys):
        raise ValueError("empty rule")
    import torch

    if matcher is None:
        from .vision import MobileMatcher

        matcher = MobileMatcher()
    prototypes = [
        COLLISION,
        "two vehicles about to crash",
        REVERSE,
        "driving against traffic",
        DWELL,
        "a vehicle waiting in one place",
        "normal traffic",
        "other unrelated activity",
    ]
    with torch.inference_mode():
        tokens = matcher.tokenize(prototypes + unknown).to(matcher.device)
        z = matcher.model.encode_text(tokens, normalize=True)
        sims = z[len(prototypes) :] @ z[: len(prototypes)].T
    intents = set(keys).intersection(INTENTS)
    for cue, score in zip(unknown, sims):
        value, index = score.max(0)
        if index >= 6 or value < 0.50:
            raise ValueError(f"Unsupported or ambiguous rule: {cue}")
        intents.add(INTENTS[int(index) // 2])
    return intents


@dataclass(frozen=True)
class Event:
    name: str
    ids: tuple
    ttc: float | None = None
    point: tuple | None = None


def intersect(a, b):
    """Entry time of two linearly translating, reduced image rectangles."""
    if hypot(a[2] - b[2], a[3] - b[3]) < 0.025:
        return None
    start, stop = 0.0, 1.5
    for axis in (0, 1):
        d = b[axis] - a[axis]
        v = b[axis + 2] - a[axis + 2]
        extent = 0.32 * (a[4 + axis] + b[4 + axis])
        if abs(v) < 1e-6:
            if abs(d) > extent:
                return None
        else:
            t0, t1 = sorted(((-extent - d) / v, (extent - d) / v))
            start, stop = max(start, t0), min(stop, t1)
            if start > stop:
                return None
    if not 0 < start < 1.5:
        return None
    center = tuple(((a[i] + b[i]) + start * (a[i + 2] + b[i + 2])) / 2 for i in (0, 1))
    if all(0 <= c <= 1 for c in center):
        return start, center
    return None


class Rules:
    """Use camera timestamps and only past, continuously observed Rust IDs."""

    def __init__(self, intents, direction=None, dwell=3.0):
        if REVERSE in intents and (not direction or not 0 < hypot(*direction) < float("inf")):
            raise ValueError("wrong-way vehicle requires a nonzero allowed image direction")
        if not isfinite(dwell) or dwell <= 0:
            raise ValueError("dwell must be positive")
        self.direction = direction
        self.dwell = dwell
        self.intents = intents
        self.history = {}
        self.pairs = set()

    def update(self, now, boxes, size, result, metric):
        _, live, _, risks = result
        events = []
        motion = {}
        self.history = {k: h for k, h in self.history.items() if k in live}
        for k, j in live.items():
            d = boxes[j]
            x, y = d.center
            x, y = x / size[0], y / size[1]
            l, t, r, b = d.xyxy
            w, h = (r - l) / size[0], (b - t) / size[1]
            prev = self.history.setdefault(k, deque())
            if prev and (now - prev[-1][0] > 0.25 or now <= prev[-1][0]):
                prev.clear()
            prev.append((now, x, y))
            window = self.dwell if DWELL in self.intents else 0.6
            while len(prev) > 1 and now - prev[1][0] >= max(0.6, window):
                prev.popleft()
            if (
                DWELL in self.intents
                and now - prev[0][0] >= self.dwell
                and all(
                    hypot(x - u, y - v) < 0.012
                    for stamp, u, v in prev
                    if now - stamp <= (self.dwell + 0.1)
                )
            ):
                events.append(Event(DWELL, (k,)))
            if len(prev) < 4 or now - prev[0][0] < 0.24:
                continue
            then, u, v = next((row for row in reversed(prev) if now - row[0] >= 0.4), prev[0])
            vx, vy = (x - u) / (now - then), (y - v) / (now - then)
            if REVERSE in self.intents and now - prev[0][0] >= 0.5:
                dx, dy = self.direction
                if (vx * dx + vy * dy) / hypot(dx, dy) < -0.032:
                    events.append(Event(REVERSE, (k,)))
            motion[k] = (x, y, vx, vy, w, h)
        if COLLISION not in self.intents:
            return events
        if metric:
            events.extend(Event(COLLISION, (a, b), ttc) for a, b, ttc in risks)
            return events
        # A separate screen-space warning for uncalibrated CCTV. Never use
        # 2D overlap to claim metric contact or a crash probability.
        pairs = set()
        for a, b in combinations(sorted(motion), 2):
            contact = intersect(motion[a], motion[b])
            if contact:
                pairs.add((a, b))
                if (a, b) in self.pairs:
                    events.append(Event(COLLISION, (a, b), *contact))
        self.pairs = pairs
        return events
