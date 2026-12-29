"""Time-consistent camera-space evidence. No access to ground truth or future frames."""

from math import dist

from .participants import rank
from .recovery import Recovery, local_rows, select_pair


def follow_through(x):
    """Rapid, sustained longitudinal closure on a slow or braking leader."""
    separation, closing, eta, miss, cosine, ratio = x[:6]
    slow_leader = x[11] < 0.22 or x[47] > 0.35
    return (
        slow_leader
        and (cosine > 0.8 or x[11] < 0.18)
        and 0.52 < separation < 1.75
        and closing > 1.15
        and 0.08 < eta < 1.25
        and miss < 0.32
        and ratio > 0.25
        and x[20] < 0.55
        and x[21] >= 2
        and x[22] > 0.16
        and x[49] > 0.42
        and x[53] > 0.8
        and x[54] >= 2
        and x[24] < 0.10
    )


class Temporal(Recovery):
    def __init__(self):
        super().__init__()
        self.previous = {}
        self.last = None

    def step(self, ts, d, alerts, threshold, reset=False):
        reset = reset or self.last is None or not 0 < ts - self.last <= 0.35
        self.last = ts
        if reset or d["camera_shift"] > 0.22:
            self.previous.clear()
        if d["camera_shift"] > 0.22:
            self.paths = type(self.paths)()
            return alerts
        return super().step(ts, d, alerts, threshold, reset)

    def candidates(self, ts, d, rows, offset):
        active = d["circulating"] and d["circulation_margin"] >= 0.45
        local = (
            [(rank(self.local, x), s) for s, x in local_rows(ts, d, self.paths.frames) if x[16]]
            if active
            else []
        )
        current = {}
        scored = []
        for p, x in rows:
            rear = follow_through(x)
            if not active and not rear:
                continue
            key = tuple(sorted(p["image_ids"]))
            old = self.previous.get(key)
            score = rank(self.model, x)
            if not p["bridged_ids"]:
                current[key] = (ts, score, p["point"])
            repeated = bool(
                old and 0 < ts - old[0] < 0.25 and dist(old[2], p["point"]) < 0.09 and old[1] > 0.25
            )
            closing = x[21] >= 2 and x[22] > 0.08 and x[24] < 0.12
            aligned = x[3] < 0.60 and x[1] > 0.50 and x[53] > 0.35
            support = max(
                (s for s, a in local if dist(a["point"], p["point"]) < 0.10), default=-5.0
            )
            if not (repeated or closing or support > 0.6) or (x[0] >= 2.8 and not aligned):
                continue
            # Reject parallel queues, and paths that stay well apart even at closest approach.
            if (x[3] > 1.65 and support < 0.6) or (
                x[4] > 0.90 and x[1] < 0.35 and x[53] < 0.4 and not aligned
            ):
                continue
            if p["bridged_ids"] and not (closing and (repeated or aligned)):
                continue
            # Center the temporal margin on the existing 1.1 pair gate.
            bonus = (
                0.25 * aligned
                + 0.16 * (support > 0.4)
                + 0.10 * repeated
                - 0.22 * (x[3] > 1.45)
                - 0.18 * (x[5] < 0.25)
            )
            if rear:
                bonus += 0.18
                if not active and score < 0.45:
                    continue
            p = dict(p, temporal=True, longitudinal=rear, repeated=repeated, raw_margin=score)
            scored.append((p, x, score + bonus + 0.20))
        self.previous = current
        return select_pair(scored, True, offset), [
            (s + 0.05, a) for s, a in local if max(a["support"], a["contact_margin"]) > 0
        ]
