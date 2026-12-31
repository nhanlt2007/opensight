"""Two grades of causal pair warnings for fixed cameras."""

from functools import lru_cache
from math import dist, hypot

from ._core import Forest
from .alerts import COLLISION
from .junction import Junction, circulation_verified
from .participants import _velocity
from .selective import Selective, _model
from .visibility import _duplicate


@lru_cache(maxsize=1)
def native_model():
    model = _model()
    return Forest(model["bias"], [[tuple(node) for node in tree] for tree in model["trees"]])


def reconnect(ts, weak, shape, tracker, visible, rows, image=None):
    """Last resort after strong matching and checked flow. Never seed or extend history."""
    h, w = shape
    missing = {
        k: q
        for k, q in tracker.history.items()
        if k not in visible and len(q) >= 2 and 0 < ts - q[-1][0] <= 0.28
    }
    if not missing or not weak:
        return set()
    candidates = []
    for j, d in enumerate(weak):
        box = tuple(c / s for c, s in zip(d.xyxy, (w, h, w, h)))
        l, t, r, b = box
        if min(box) < 0 or max(box) > 1 or any(_duplicate(box, row[2:]) for row in rows):
            continue
        color = None
        if image is not None:
            from .visibility import signatures

            color = signatures([(d.label, d.score, *box)], image).get(0)
        for k, q in missing.items():
            seen, x, y, a, c = q[-1]
            if not (0.55 * a < r - l < 1.8 * a and 0.55 * c < b - t < 1.8 * c):
                continue
            vx, vy = _velocity(q)
            dt = ts - seen
            residual = hypot(((l + r) / 2 - x - vx * dt) / a, ((t + b) / 2 - y - vy * dt) / c)
            if image is not None:
                if color is None or k not in tracker.colors:
                    continue
                delta = dist(color, tracker.colors[k]) / 442.0
                # A tentative box cannot inherit the ID of an adjacent
                # car whose body colour or trajectory disagrees.
                if delta > 0.22 or residual > 0.32 or (dt > 0.2 and delta > 0.13):
                    continue
                residual += 0.55 * delta
            if residual < 0.42:
                candidates.append((residual, k, j, (d.label, d.score, *box)))
    restored = set()
    for cost, k, j, row in sorted(candidates):
        # Mutual best with a separation margin on both sides.
        if any(
            (i == k or n == j) and (i, n) != (k, j) and alt < cost + 0.1
            for alt, i, n, _ in candidates
        ):
            continue
        if any(_duplicate(row[2:], other[2:]) for other in rows):
            continue
        visible[k] = len(rows)
        restored.add(k)
        rows.append(row)
    return restored


def intercept(v, offset):
    """Two moving vehicles on converging courses with local motion and contact support."""
    gap, closing, _, miss, cosine, ratio = v[:6]
    return (
        0.45 < gap < 2.10
        and closing > 0.75
        and miss < 0.85
        and -0.94 < cosine < 0.80
        and v[11] > 0.30
        and ratio > 0.25
        and v[25] > 1.5 + offset
        and v[28] > 0.55
        and v[31] > 0.75
        and v[53] > 0.50
        and v[36] < 0.16
        and v[54] >= 1
    )


class Anticipate(Junction):
    def __init__(self, verified_only=False, *, ranker=None):
        super().__init__()
        self.model = native_model() if ranker is None else ranker
        self.verified_only = verified_only
        self.issued = {}

    def circulating_margin(self, v):
        # Reward motion by both participants before a turn or braking maneuver.
        return self.model.score(v) + 3.4 + 0.5 * min(1.2, v[13])

    def candidates(self, ts, d, rows, offset):
        best, choices = Selective.candidates(self, ts, d, rows, offset)
        if not self.active:
            if best or self.ambiguous:
                return best, choices
            matches = [
                (min(1.25, 0.45 * v[25]), dict(p, intercept=True, alert_grade="early"), False)
                for p, v in rows
                if not p["bridged_ids"] and len(set(p["image_ids"])) == 2 and intercept(v, offset)
            ]
            self.ambiguous = len(matches) > 1
            return (matches[0] if len(matches) == 1 else None), []
        if not best:
            return None, []
        _, p, _ = best
        v = next(v for pair, v in rows if pair["image_ids"] == p["image_ids"])
        verified = p["repeated"] and circulation_verified(v, self.model.score(v) + 3.4, offset)
        if not verified and v[1] <= 0.20:
            return None, []
        p["alert_grade"] = "verified" if verified else "early"
        return best, choices

    def step(self, ts, d, alerts, threshold, reset=False):
        active = d["circulating"] and d["circulation_margin"] >= 0.55
        if (
            reset
            or self.active != active
            or self.last is None
            or not 0 < ts - self.last <= 0.35
            or d["camera_shift"] > 0.22
        ):
            self.issued.clear()
        self.issued = {ids: t for ids, t in self.issued.items() if ts - t < 0.40}
        results = super().step(ts, d, alerts, threshold, reset)
        d.pop("junction", None)
        d["anticipate"] = True
        out = []
        for a in results:
            if a["kind"] == COLLISION:
                a.pop("junction", None)
                a["anticipate"] = True
                if a.setdefault("alert_grade", "verified") == "early":
                    ids = tuple(sorted(a["image_ids"]))
                    if self.verified_only or ids in self.issued:
                        continue
                    self.issued[ids] = ts
            out.append(a)
        return out
