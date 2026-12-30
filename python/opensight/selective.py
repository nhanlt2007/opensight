"""Optional fixed-camera policy with separate circulating and straight-road evidence."""

import json
from functools import lru_cache
from math import dist
from pathlib import Path

from .advance import eligible, stopped_leader
from .alerts import COLLISION
from .participants import rank
from .recovery import Paths, Recovery
from .temporal import follow_through


def approach(v):
    """Reject scale changes on distant parallel traffic and glancing passes."""
    gap, rate, _, miss, cosine, ratio = v[:6]
    return (
        0.45 < gap < 1.65
        and (max(v[18:20]) >= 0.10 or (gap < 1 and v[20] > 0.1 and ratio > 0.45))
        and rate > 0.48
        and (gap - 0.65) / rate < 1.15
        and miss < 0.5
        and ratio > 0.3
        and v[21] >= 2
        and v[22] > 0.12
        and v[24] < 0.16
        and v[49] > 0.26
        and v[53] > 0.52
        and v[54] >= 2
        and (cosine < 0.88 or v[11] < 0.22 or (v[47] > 0.28 and v[1] > v[11]))
    )


@lru_cache(maxsize=1)
def _model():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


class Selective(Recovery):
    """Keep one identifiable pair. Only direct observations can seed a bridge."""

    def __init__(self):
        self.model = _model()
        self.upstream = set()
        self.paths = Paths()
        self.previous = {}
        self.last = None
        self.active = None

    def step(self, ts, d, alerts, threshold, reset=False):
        active = d["circulating"] and d["circulation_margin"] >= 0.55
        reset = reset or self.last is None or not 0 < ts - self.last <= 0.35
        self.last = ts
        self.upstream = {
            tuple(sorted(a["image_ids"]))
            for a in alerts
            if a["kind"] == COLLISION and a.get("image_ids")
        }
        others = [a for a in alerts if a["kind"] != COLLISION]
        d["selective"] = True
        if reset or self.active != active or d["camera_shift"] > 0.22:
            self.previous.clear()
            self.paths = Paths()
        self.active = active
        if d["camera_shift"] > 0.22:
            return others
        return super().step(ts, d, others, threshold)

    def circulating_margin(self, v):
        return rank(self.model, v) + 3.4

    def candidates(self, ts, d, rows, offset):
        self.ambiguous = False
        current = {}
        proposals = []
        for p, v in rows:
            key = tuple(sorted(p["image_ids"]))
            hidden = p["bridged_ids"]
            if (
                len(key) != 2
                or key[0] == key[1]
                or len(hidden) > 1
                or not set(hidden).issubset(key)
                or not eligible(v)
            ):
                continue
            old = self.previous.get(key)
            repeated = bool(
                old
                and 0 < ts - old[0] <= 0.25
                and dist(old[1], p["point"]) < (0.11 if hidden else 0.16)
            )
            if hidden and (not repeated or v[21] < 2 or v[22] < 0.08 or v[24] > 0.11):
                continue
            rear = stopped_leader(v) or follow_through(v)
            if self.active:
                if v[4] > 0.9 and max(v[1], v[53]) < 0.38:
                    continue
                margin = self.circulating_margin(v)
            else:
                crossing = (
                    key in self.upstream
                    and v[4] < 0.8
                    and v[1] > 0.45
                    and v[0] < 2
                    and v[3] < 0.65
                    and v[5] > 0.25
                    and v[22] > 0.1
                    and max(v[18:20]) > 0.07
                )
                # A slow approach to a stationary leader can still be significant
                # for large nearby vehicles with a stable trajectory.
                near = max(v[18:20]) >= 0.14
                if (
                    near
                    and v[11] < 0.15
                    and 0.55 < v[0] < 1.15
                    and v[3] < 0.32
                    and v[5] > 0.40
                    and v[21] >= 3
                    and v[22] > 0.12
                    and v[24] < 0.10
                    and v[53] > 0.45
                    and v[1] > 0.40
                ):
                    rear = True
                if not (approach(v) or crossing or (rear and near)):
                    continue
                aligned = v[3] < 0.35 and (v[11] < 0.20 or v[4] > 0.88)
                rear = rear or (aligned and v[53] > 0.8 and v[20] < 0.5)
                if not rear and key not in self.upstream:
                    continue
                margin = min(1.5, v[53]) + 0.4 * v[5] - v[3] - 0.25
            if not hidden:
                current[key] = (ts, p["point"], margin)
            score = margin
            if repeated:
                score += 0.2 * max(0.0, min(1.0, old[2]))
            if not self.active and not repeated:
                continue
            if hidden:
                if old[2] < 0:
                    continue
                score -= 0.35
            if score >= offset:
                proposal = dict(
                    p,
                    selective=True,
                    repeated=repeated,
                    longitudinal=rear,
                    corroborated=key in self.upstream,
                    selective_margin=margin,
                )
                proposals.append((score, proposal, rear))
        self.previous = current
        if not proposals:
            return None, []
        proposals.sort(key=lambda a: a[0], reverse=True)
        score, best, _ = proposals[0]
        for other, q, _ in proposals[1:]:
            if score - other < 0.15 and (
                set(best["image_ids"]).intersection(q["image_ids"])
                or dist(best["point"], q["point"]) < 0.065
            ):
                self.ambiguous = True
                return None, []
        return proposals[0], []
