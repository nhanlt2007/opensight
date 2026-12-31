"""Rank fixed-camera conflicts with hard negatives and causal pair history."""

import json
from functools import lru_cache
from math import dist, isfinite
from pathlib import Path

from ._core import Forest
from .advance import eligible
from .alerts import COLLISION
from .anticipation import Anticipate
from .arc import model as arc_model
from .converge import Converge


@lru_cache(maxsize=1)
def model():
    obj = json.loads(Path(__file__).with_name("margin.json").read_text())
    return Forest(obj["bias"], [[tuple(node) for node in tree] for tree in obj["trees"]])


def rank_pair(v, margin, prior, hidden):
    """Score a candidate only after validating both measurements."""
    gap, rate, _, miss, cosine, ratio = v[:6]
    if prior is None or rate <= 0.20 or miss >= 1.25 or ratio <= 0.12 or gap >= 2.6:
        return None
    if gap >= prior[3] or v[22] <= 0.08 or v[24] >= 0.12 or prior[2] < -3:
        return None
    if hidden and (prior[2] < 0 or v[24] >= 0.10 or miss >= 0.90):
        return None
    if cosine < -0.95 and (rate < 0.55 or v[22] < 0.15 or miss >= 0.60):
        return None
    support = min(2.0, prior[2])
    score = margin + 0.45 * support + 0.5
    if hidden:
        return score - 0.65
    # A nearby follower can close on a braking leader before the crossing
    # score rises. Require shrinking separation and consistent box sizes.
    if (
        cosine > 0.8
        and gap < 1.5
        and miss < 0.85
        and ratio > 0.25
        and v[21] >= 2
        and rate > 0.38
        and v[53] > 0.25
    ):
        score = max(score, margin + 1.5)
    return score


class Persistence(Converge):
    """Preserve the straight-road selector and rerank circulating traffic."""

    def __init__(self):
        Anticipate.__init__(self, ranker=model())
        self.arc = arc_model()

    def candidates(self, ts, d, rows, offset):
        if not self.active:
            return super().candidates(ts, d, rows, offset)
        self.ambiguous = False
        current = {}
        choices = []
        for pair, v in rows:
            ids = tuple(sorted(pair["image_ids"]))
            hidden = pair["bridged_ids"]
            point = pair["point"]
            if (
                len(ids) != 2
                or ids[0] == ids[1]
                or len(hidden) > 1
                or not set(hidden).issubset(ids)
                or not all(map(isfinite, point))
                or not all(map(isfinite, v))
                or not eligible(v)
                or v[4] > 0.9
                and max(v[1], v[53]) < 0.38
            ):
                continue
            old = self.previous.get(ids)
            if old and (not 0 < ts - old[0] <= 0.25 or dist(point, old[1]) >= 0.12):
                old = None
            recent = self.model.score(v)
            base = self.arc.score(v)
            margin = 0.60 * recent + 0.40 * base
            if not hidden:
                current[ids] = (ts, tuple(point), margin, v[0])
            score = rank_pair(v, margin, old, hidden)
            if score is None or score < offset:
                continue
            verified = old is not None and not hidden and min(base, recent) >= 0 and old[2] >= 0
            event = dict(
                pair,
                repeated=old is not None,
                arc_margin=base,
                control_margin=recent,
                alert_grade="verified" if verified else "early",
            )
            choices.append((score, event, False))
        self.previous = current
        if not choices:
            return None, []
        choices.sort(key=lambda z: -z[0])
        value, winner, _ = choices[0]
        if any(
            value - other < 0.20
            and (
                set(winner["image_ids"]).intersection(p["image_ids"])
                or dist(winner["point"], p["point"]) < 0.065
            )
            for other, p, _ in choices[1:]
        ):
            self.ambiguous = True
            return None, []
        return choices[0], []

    def step(self, ts, d, alerts, threshold, reset=False):
        out = Anticipate.step(self, ts, d, alerts, threshold, reset)
        d.pop("anticipate", None)
        d["persistence"] = True
        for event in out:
            if event["kind"] == COLLISION:
                event.pop("anticipate", None)
                event["persistence"] = True
        return out
