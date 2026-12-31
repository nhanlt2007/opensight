"""Fixed-camera alerts using a temporal ranker trained on normal traffic."""

import json
from functools import lru_cache
from math import dist
from pathlib import Path

from ._core import Forest
from .advance import eligible
from .alerts import COLLISION
from .anticipation import Anticipate
from .junction import Junction


@lru_cache(maxsize=1)
def model():
    obj = json.loads(Path(__file__).with_suffix(".json").read_text())
    return Forest(obj["bias"], [[tuple(node) for node in tree] for tree in obj["trees"]])


def merging(v, offset):
    """Shallow-angle convergence needs independent evidence of local contact."""
    gap, closing, _, miss, cosine, ratio = v[:6]
    return (
        0.50 < gap < 1.40
        and closing > 0.34
        and miss < 0.46
        and cosine > 0.72
        and v[11] > 0.30
        and ratio > 0.18
        and v[25] > 1.15 + offset
        and v[28] > 0.75
        and v[31] > 0.95
        and v[53] > 0.20
        and v[36] < 0.14
        and v[54] >= 1
        and v[22] > 0.10
    )


class Converge(Anticipate):
    def __init__(self):
        super().__init__(ranker=model())

    def candidates(self, ts, d, rows, offset):
        if not self.active:
            best, choices = super().candidates(ts, d, rows, offset)
            if best or self.ambiguous:
                return best, choices
            pairs = [
                (min(1.5, v[25] * 0.45), dict(p, merging=True), False)
                for p, v in rows
                if not p["bridged_ids"] and len(set(p["image_ids"])) == 2 and merging(v, offset)
            ]
            return (pairs[0] if len(pairs) == 1 else None), []
        current = {}
        proposals = []
        for p, v in rows:
            ids = tuple(sorted(p["image_ids"]))
            hidden = p["bridged_ids"]
            if len(ids) != 2 or ids[0] == ids[1] or not eligible(v):
                continue
            if v[4] > 0.9 and max(v[1], v[53]) < 0.38:
                continue
            previous = self.previous.get(ids)
            same = bool(
                previous and 0 < ts - previous[0] <= 0.25 and dist(p["point"], previous[1]) < 0.12
            )
            if hidden and (len(hidden) != 1 or hidden[0] not in ids or not same or previous[2] < 0):
                continue
            score = self.model.score(v)
            if not hidden:
                current[ids] = (ts, p["point"], score)
            if v[3] >= 1.15 or v[1] <= 0.35 or v[21] < 1 or v[22] <= 0.08:
                continue
            prior = max(-3.0, min(3.0, previous[2])) if same else -3.0
            combined = score + 0.35 * prior - 0.55 * bool(hidden)
            if combined >= 0.55 + offset:
                proposals.append(
                    (combined, dict(p, repeated=same, convergence_margin=score), False)
                )
        self.previous = current
        proposals.sort(key=lambda z: -z[0])
        if not proposals:
            return None, []
        score, best, _ = proposals[0]
        if any(
            score - s < 0.2
            and (
                set(best["image_ids"]).intersection(q["image_ids"])
                or dist(best["point"], q["point"]) < 0.065
            )
            for s, q, _ in proposals[1:]
        ):
            return None, []
        return proposals[0], []

    def step(self, ts, d, alerts, threshold, reset=False):
        results = Junction.step(self, ts, d, alerts, threshold, reset)
        d.pop("junction", None)
        d["converge"] = True
        for event in results:
            if event["kind"] == COLLISION:
                event.pop("junction", None)
                event.pop("alert_grade", None)
                event["converge"] = True
        return results
