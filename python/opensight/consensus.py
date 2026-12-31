"""Conservative pair selection for fixed cameras with circulating traffic."""

from math import dist, isfinite

from .advance import eligible
from .alerts import COLLISION
from .anticipation import Anticipate
from .arc import model as arc_model
from .converge import Converge
from .converge import model as converge_model


class Consensus(Converge):
    """Require agreement of two motion rankers and a measured decrease in distance.

    Both rankers use related training data. Their minimum is a conservative
    ranking statistic, not an independent check or a probability.
    """

    def __init__(self):
        Anticipate.__init__(self, ranker=arc_model())
        self.second = converge_model()

    def candidates(self, ts, d, rows, offset):
        self.ambiguous = False
        if not self.active:
            return super().candidates(ts, d, rows, offset)

        current = {}
        choices = []
        for pair, v in rows:
            ids = tuple(sorted(pair["image_ids"]))
            hidden = pair["bridged_ids"]
            point = pair["point"]
            if (
                len(ids) != 2
                or ids[0] == ids[1]
                or not eligible(v)
                or not all(map(isfinite, v))
                or not all(map(isfinite, point))
                or (v[4] > 0.9 and max(v[1], v[53]) < 0.38)
            ):
                continue

            prev = self.previous.get(ids)
            first = self.model.score(v)
            if not hidden:
                current[ids] = (ts, point, first, v[0])
            if (
                not prev
                or not 0 < ts - prev[0] <= 0.25
                or dist(point, prev[1]) >= 0.12
                or prev[2] < -2.5
                or v[1] <= 0.40
                or v[3] >= 0.90
                or v[21] < 2
                or v[22] <= 0.12
            ):
                continue
            # One short gap may continue a directly measured approach. A projected
            # pair cannot seed another projection or inherit a competing vehicle.
            if hidden and (
                len(hidden) != 1
                or hidden[0] not in ids
                or prev[2] < 0
                or v[0] >= prev[3]
                or v[24] > 0.10
            ):
                continue
            second = self.second.score(v)
            score = min(first, second) + 0.65 - 0.65 * bool(hidden)
            if score < offset:
                continue
            proposal = dict(
                pair,
                repeated=True,
                arc_margin=first,
                convergence_margin=second,
                alert_grade="early" if hidden else "verified",
            )
            choices.append((score, proposal, False))
        self.previous = current
        if not choices:
            return None, []
        choices.sort(key=lambda r: -r[0])
        score, winner, _ = choices[0]
        if any(
            score - other < 0.2
            and (
                set(winner["image_ids"]).intersection(candidate["image_ids"])
                or dist(winner["point"], candidate["point"]) < 0.065
            )
            for other, candidate, _ in choices[1:]
        ):
            self.ambiguous = True
            return None, []
        return choices[0], []

    def step(self, ts, d, alerts, threshold, reset=False):
        result = Anticipate.step(self, ts, d, alerts, threshold, reset)
        d.pop("anticipate", None)
        d["consensus"] = True
        for event in result:
            if event["kind"] == COLLISION:
                event.pop("anticipate", None)
                event["consensus"] = True
        return result
