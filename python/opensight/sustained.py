"""Recover persistent approaches while requiring repeat support for opposed motion."""

from math import dist, isfinite

from .advance import eligible
from .alerts import COLLISION
from .consensus import Consensus


def closing(v):
    """Check current and earlier projections in units of mean vehicle extent."""
    return (
        v[1] > 0.45
        and v[0] - 0.70 < 1.5 * v[1]
        and v[3] < 1.10
        and v[4] > -0.92
        and v[5] > 0.15
        and v[22] > 0.30
        and v[24] < 0.10
        and v[42] < 0.65
        and v[53] > 0.50
        and v[54] >= 3
    )


class Sustained(Consensus):
    """Fallback only after the main selector finds no qualifying pair."""

    def __init__(self):
        super().__init__()
        self.approaches = {}
        self.opposed = None
        self.headings = {}

    def candidates(self, ts, d, rows, offset):
        self.headings = {tuple(sorted(p["image_ids"])): v[4] for p, v in rows}
        result = super().candidates(ts, d, rows, offset)
        previous = self.approaches
        current = {}
        self.approaches = current
        # Never break a tie from the primary selector or replace its winner.
        allow = result[0] is None and not self.ambiguous
        proposals = []
        for pair, v in rows:
            ids = tuple(sorted(pair["image_ids"]))
            point = pair["point"]
            if (
                len(ids) != 2
                or ids[0] == ids[1]
                or pair["bridged_ids"]
                or not eligible(v)
                or not all(map(isfinite, v))
                or not all(map(isfinite, point))
                or (v[4] > 0.9 and max(v[1], v[53]) < 0.38)
            ):
                continue
            current[ids] = (ts, tuple(point), list(v))
            prior = previous.get(ids)
            if not allow or not prior or not closing(v):
                continue
            time, origin, old = prior
            if not 0 < ts - time <= 0.25 or dist(point, origin) >= 0.12 or old[0] <= v[0]:
                continue
            # Use the same ranker for both observations. Bound the prior so it
            # cannot dominate a fresh negative decision from both models.
            a = self.model.score(v)
            b = self.second.score(v)
            prior_margin = max(-3.0, min(2.0, self.model.score(old)))
            score = 0.5 * (a + b) + 0.20 * prior_margin + 0.75
            if score >= offset:
                event = dict(
                    pair,
                    repeated=True,
                    sustained_approach=True,
                    arc_margin=a,
                    convergence_margin=b,
                    prior_margin=prior_margin,
                    alert_grade="early",
                )
                proposals.append((score, event, False))
        if not proposals:
            return result
        proposals.sort(key=lambda x: -x[0])
        score, best, _ = proposals[0]
        if any(
            score - other < 0.20
            and (
                set(best["image_ids"]).intersection(p["image_ids"])
                or dist(best["point"], p["point"]) < 0.065
            )
            for other, p, _ in proposals[1:]
        ):
            self.ambiguous = True
            return None, []
        return proposals[0], []

    def step(self, ts, d, alerts, threshold, reset=False):
        active = d["circulating"] and d["circulation_margin"] >= 0.55
        if (
            reset
            or active != self.active
            or self.last is None
            or not 0 < ts - self.last <= 0.35
            or d["camera_shift"] > 0.22
        ):
            self.approaches.clear()
            self.opposed = None
        self.headings = {}
        previous = self.opposed
        self.opposed = None
        results = super().step(ts, d, alerts, threshold, reset)
        d.pop("consensus", None)
        d["sustained"] = True
        emitted = []
        for event in results:
            if event["kind"] == COLLISION:
                event.pop("consensus", None)
                event["sustained"] = True
                ids = tuple(sorted(event["image_ids"]))
                if self.headings.get(ids, 1) < -0.95:
                    if not event.get("bridged_ids"):
                        self.opposed = (ts, ids, event["point"])
                    if (
                        not self.opposed
                        or not previous
                        or ids != previous[1]
                        or not 0 < ts - previous[0] <= 0.25
                        or dist(event["point"], previous[2]) >= 0.10
                    ):
                        # This proposal never reached the caller. Do not let it
                        # consume the early-report cooldown for the pair.
                        if self.issued.get(ids) == ts:
                            del self.issued[ids]
                        continue
                    event["opposed_confirmed"] = True
            emitted.append(event)
        return emitted
