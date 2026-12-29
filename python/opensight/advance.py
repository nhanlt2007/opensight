"""Causal early warning from observed motion before a potential conflict."""

import json
from math import dist
from pathlib import Path

from .alerts import COLLISION
from .confirmation import PairConfirmation
from .participants import rank
from .recovery import Paths, Recovery
from .temporal import follow_through


def eligible(v):
    """Admit relative motion from a current, previous or sustained approach."""
    return (
        max(v[1], v[41], v[53]) > 0.22
        and (v[1] > 0.1 or v[22] > 0.1)
        and (v[3] < 1.6 or v[42] < 1.4)
        and v[5] > 0.11
        and v[36] < 0.22
    )


def stopped_leader(v):
    """Closing on a nearly stopped leader. Allow contact before the centers coincide."""
    gap, rate, _, miss, cosine, ratio = v[:6]
    return (
        0.58 < gap < 1.85
        and rate > 0.45
        and (gap - 0.65) / rate < 1.15
        and miss < 0.34
        and (cosine > 0.82 or v[11] < 0.17)
        and v[10] > 0.28
        and ratio > 0.28
        and v[20] < 0.40
        and v[21] >= 2
        and v[22] > 0.11
        and v[24] < 0.2
        and v[49] > 0.18
        and v[53] > 0.42
        and v[54] >= 2
        and (v[11] < 0.17 or v[47] > 0.25)
    )


class Advance(Recovery):
    """Early pair candidates in circulating views and sustained rear closures elsewhere."""

    def __init__(self, roundabout=False):
        self.roundabout = roundabout
        self.model = json.loads(Path(__file__).with_suffix(".json").read_text())
        self.paths = Paths()
        self.previous = {}
        self.last = None
        self.gate = PairConfirmation()

    def step(self, ts, d, alerts, threshold, reset=False):
        reset = reset or self.last is None or not 0 < ts - self.last <= 0.35
        self.last = ts
        if reset or d["camera_shift"] > 0.22:
            self.paths = Paths()
            self.previous.clear()
            self.gate = PairConfirmation()
        d["advance"] = True
        d["advance_roundabout"] = self.roundabout
        if d["camera_shift"] > 0.22:
            return [a for a in alerts if a["kind"] != COLLISION]
        result = super().step(ts, d, alerts, threshold)
        # Only use a single observation for a confident roundabout view.
        # Elsewhere require independent agreement across reports of a pair.
        if d["circulating"] and d["circulation_margin"] >= 0.55:
            self.gate = PairConfirmation()
            return result
        confirmed = self.gate.filter(ts, result)
        # Two direct observations can suffice for a well established approach
        # to a stopped leader. Never accelerate a projected or ambiguous pair.
        known = {tuple(sorted(a["image_ids"])) for a in confirmed if a["kind"] == COLLISION}
        for a in result:
            if a.get("sustained_rear") and tuple(sorted(a["image_ids"])) not in known:
                confirmed.append(a)
        return confirmed

    def candidates(self, ts, d, rows, offset):
        active = d["circulating"] and d["circulation_margin"] >= 0.55
        current = {}
        proposals = []
        for p, v in rows:
            if not eligible(v) or v[4] > 0.90 and max(v[1], v[53]) < 0.38:
                continue
            rear = stopped_leader(v) or follow_through(v)
            if not active and not rear:
                continue
            key = tuple(sorted(p["image_ids"]))
            if len(key) != 2 or len(set(key)) != 2 or len(p["bridged_ids"]) > 1:
                continue
            old = self.previous.get(key)
            consistent = bool(old and 0 < ts - old[0] <= 0.25 and dist(old[1], p["point"]) < 0.11)
            hidden = bool(p["bridged_ids"])
            if hidden and (not consistent or v[21] < 2 or v[22] < 0.08 or v[24] > 0.11):
                continue
            raw = rank(self.model, v)
            if not hidden:
                current[key] = (ts, p["point"], raw, rear)
            score = 0.75 * raw + 0.25 * old[2] if consistent else raw
            sustained = bool(
                consistent
                and old[3]
                and rear
                and not hidden
                and ts - old[0] >= 0.075
                and v[21] >= 3
                and v[49] > 0.28
                and v[3] < 0.3
                and v[11] < 0.15
                and v[20] < 0.20
                and v[5] > 0.32
            )
            if rear and (not active or sustained):
                # Keep the geometric branch independent of the roundabout score.
                score = max(score, 0.6 + min(1.5, v[53]) - 0.5 * v[3])
            score -= 0.35 * hidden
            # A known roundabout can request a more sensitive operating point.
            # Keep the visual scene check in both modes.
            minimum = -0.85 if active and self.roundabout else 0.20
            if score < minimum + offset:
                continue
            candidate = dict(
                p,
                advance=True,
                early_margin=raw,
                longitudinal=rear,
                repeated=consistent,
                sustained_rear=sustained,
            )
            proposals.append((score, candidate, rear))
        self.previous = current
        if not proposals:
            return None, []
        proposals.sort(key=lambda item: item[0], reverse=True)
        best = proposals[0]
        if any(
            best[0] - score < 0.12 and set(best[1]["image_ids"]).intersection(q["image_ids"])
            for score, q, _ in proposals[1:]
        ):
            return None, []
        return best, []
