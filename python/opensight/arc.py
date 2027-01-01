"""Fixed-camera roundabout warnings and a second observation for weak vehicles."""

import json
from functools import lru_cache
from math import dist, hypot, isfinite
from pathlib import Path

from ._core import Forest
from .advance import eligible
from .alerts import COLLISION
from .anticipation import Anticipate, native_model
from .converge import Converge
from .visibility import _duplicate


def corroborate(weak, prior, strong, *, partial=False, anchored=False, partial_tracks=False):
    """Match fresh low-confidence boxes to LK predictions from the last keyframe.

    Require a unique partner on both sides. Only a fresh detector box can
    become a measurement, never an extrapolated position.
    """
    edges = []
    for i, d in enumerate(weak):
        l, t, r, b = d.xyxy
        w, h = r - l, b - t
        if (
            min(w, h) < 5
            or not all(map(isfinite, d.xyxy))
            or any(_duplicate(d.xyxy, s.xyxy) for s in strong)
        ):
            continue
        for j, old in enumerate(prior):
            faint = min(old.score, d.score) < 0.07
            anchor = anchored and partial and 0.03 <= d.score < 0.045 and old.score >= 0.12
            # Only an unambiguous high-confidence track can support a very
            # faint box. Do not seed a new weak-to-weak chain from it.
            dim = partial_tracks and partial and 0.02 <= d.score < 0.03 and old.score >= 0.25
            anchor = anchor or dim
            if old.label != d.label or (
                not anchor
                and faint
                and (
                    not partial or min(old.score, d.score) < 0.045 or max(old.score, d.score) < 0.08
                )
            ):
                continue
            x, y, u, v = old.xyxy
            if not (0.60 * w < u - x < 1.6 * w and 0.60 * h < v - y < 1.6 * h):
                continue
            residual = hypot((l + r - x - u) / (w + u - x), (t + b - y - v) / (h + v - y))
            if residual < (0.14 if dim else 0.18 if anchor else 0.24 if faint else 0.36):
                edges.append((residual, i, j))
    supported = set()
    for cost, i, j in edges:
        if any(
            (k == i or n == j) and (k, n) != (i, j) and alt < cost + 0.10 for alt, k, n in edges
        ):
            continue
        supported.add(i)
    return (
        [d for i, d in enumerate(weak) if i in supported],
        [d for i, d in enumerate(weak) if i not in supported],
    )


@lru_cache(maxsize=1)
def model():
    obj = json.loads(Path(__file__).with_suffix(".json").read_text())
    return Forest(obj["bias"], [[tuple(node) for node in tree] for tree in obj["trees"]])


class Arc(Converge):
    """Preserve the previous straight-road checks and re-rank circulating pairs."""

    def __init__(self, verified_only=False):
        Anticipate.__init__(self, verified_only, ranker=model())
        self.onset = native_model()

    def candidates(self, ts, d, rows, offset):
        if not self.active:
            return super().candidates(ts, d, rows, offset)
        current = {}
        choices = []
        for p, v in rows:
            ids = tuple(sorted(p["image_ids"]))
            hidden = p["bridged_ids"]
            if len(ids) != 2 or ids[0] == ids[1] or not eligible(v):
                continue
            if v[4] > 0.90 and max(v[1], v[53]) < 0.38:
                continue
            prev = self.previous.get(ids)
            same = bool(prev and 0 < ts - prev[0] <= 0.25 and dist(p["point"], prev[1]) < 0.12)
            if hidden and (
                len(hidden) != 1
                or hidden[0] not in ids
                or not same
                or prev[2] < 0
                or v[22] < 0.08
                or v[24] > 0.11
            ):
                continue
            margin = self.model.score(v)
            onset = self.onset.score(v) + 3.4 + 0.5 * min(1.2, v[13])
            if not hidden:
                current[ids] = (ts, p["point"], margin, onset)
            if v[1] <= 0.20:
                continue
            # Limit the influence of location-specific evidence on early recall.
            score = onset + 0.25 + 0.25 * max(-2, min(2, margin))
            if same:
                score += 0.2 * max(0, min(1, prev[3]))
            score -= 0.55 * bool(hidden)
            if score < offset:
                continue
            verified = (
                same
                and not hidden
                and prev[2] >= -1
                and margin >= 0.5 + offset
                and v[1] > 0.30
                and v[3] < 1.25
            )
            result = dict(
                p,
                repeated=same,
                arc_margin=margin,
                onset_margin=onset,
                alert_grade="verified" if verified else "early",
            )
            choices.append((score, result, False))
        self.previous = current
        if not choices:
            return None, []
        choices.sort(key=lambda z: -z[0])
        score, best, _ = choices[0]
        if any(
            score - s < 0.15
            and (
                set(best["image_ids"]).intersection(q["image_ids"])
                or dist(best["point"], q["point"]) < 0.065
            )
            for s, q, _ in choices[1:]
        ):
            return None, []
        return choices[0], []

    def step(self, ts, d, alerts, threshold, reset=False):
        results = Anticipate.step(self, ts, d, alerts, threshold, reset)
        d.pop("anticipate", None)
        d["arc"] = True
        for event in results:
            if event["kind"] == COLLISION:
                event.pop("anticipate", None)
                event["arc"] = True
        return results
