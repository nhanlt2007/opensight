"""Causal conflict verification on fixed cameras."""

from math import dist

from .alerts import COLLISION
from .selective import Selective


def resolve_overlap(match, costs, seen, history):
    """Repair a greedy assignment only inside a pair of overlapping detections.

    All edges must already have passed appearance and motion gates. Limit each
    track to one change and never evict an existing match for a new identity.
    """
    boxes = {j: sample for j, _, sample in seen}
    edges = {(k, j): c for c, k, j in costs}
    occupied = {k: j for j, k in match.items()}
    repairs = []
    for cost, owner, j in costs:
        if j in match or owner not in occupied or len(history[owner]) < 3 or cost > 0.45:
            continue
        other = occupied[owner]
        _, x, y, w, h = boxes[j]
        _, u, v, a, b = boxes[other]
        if abs(x - u) >= (w + a) / 2 or abs(y - v) >= (h + b) / 2:
            continue
        for alt, k, index in costs:
            if index == other and k not in occupied and len(history[k]) >= 3 and alt < 0.55:
                repairs.append((cost + alt - edges[owner, other], j, k, other, owner))
    changed = set()
    for delta, j, k, other, owner in sorted(repairs):
        if delta < 0.55 and j not in match and k not in occupied and other not in changed:
            match[j], match[other] = owner, k
            occupied[owner], occupied[k] = j, other
            changed.update((j, other))
    # Prefer the lower total residual when both tracks are already matched.
    occupied = {k: j for j, k in match.items()}
    options = []
    for cost, k, j in costs:
        if k not in occupied or j not in match or match[j] == k:
            continue
        other = occupied[k]
        owner = match[j]
        if other >= j or min(len(history[k]), len(history[owner])) < 3:
            continue
        _, x, y, w, h = boxes[j]
        _, u, v, a, b = boxes[other]
        if abs(x - u) >= (w + a) / 2 or abs(y - v) >= (h + b) / 2:
            continue
        alt = edges.get((owner, other))
        if alt is None or max(alt, cost) > 0.60:
            continue
        gain = edges[k, other] + edges[owner, j] - alt - cost
        if gain > 0.08:
            options.append((-gain, j, other))
    for _, j, other in sorted(options):
        if j not in changed and other not in changed:
            match[j], match[other] = match[other], match[j]
            changed.update((j, other))


def transverse(a):
    """Require actual approach across the image, not just overlapping boxes."""
    g = a.get("geometry")
    if not g or not a.get("image_ids") or a.get("source") != "image_pair" or not g["crossing"]:
        return False
    return (
        -0.94 < a["heading_cosine"] < 0.85
        and a["slower_speed"] > 0.45
        and a.get("gap_drop", 0) > 0.10
        and g["alignment"] > 0.68
        and g["closing"] > 0.80
        and g["miss_widths"] < 0.82
        and g["size_ratio"] > 0.11
        and (g["size_ratio"] >= 0.25 or a.get("local_support", -5) > 0.30)
        and g["drift"] < 0.065
        and g["residual"] < 0.40
        and 0 <= g["approach_s"] <= 1.5
        and g["persistence"] >= 0.08
        and (a.get("local_support", -5) > 0.25 or a.get("pair_quality", -5) > 2.0)
    )


def circulation_verified(v, margin, offset=0.0):
    return (
        v[21] >= 2
        and v[22] > 0.10
        and v[24] < 0.14
        and v[1] > 0.50
        and v[3] < 0.65
        and v[5] > 0.20
        and (margin >= 6.4 + offset or (margin >= 4.4 + offset and v[31] > 0.25))
    )


class Junction(Selective):
    def __init__(self):
        super().__init__()
        self.crossings = {}

    def candidates(self, ts, d, rows, offset):
        best, choices = super().candidates(ts, d, rows, offset)
        if not best or not self.active:
            return best, choices
        _score, p, _ = best
        # Keep proposals available for offline inspection. They must never
        # reach the audible alarm, webhooks or collision cooldown.
        d["junction_candidate"] = {
            k: p[k] for k in ("image_ids", "point", "bridged_ids", "selective_margin")
        }
        if not p["repeated"]:
            return None, []
        v = next(v for pair, v in rows if pair["image_ids"] == p["image_ids"])
        # Rank is uncalibrated. Demand convergence and either a high
        # margin or independent evidence at the same image location.
        if not circulation_verified(v, p["selective_margin"], offset):
            return None, []
        return best, choices

    def step(self, ts, d, alerts, threshold, reset=False):
        active = d["circulating"] and d["circulation_margin"] >= 0.55
        if (
            reset
            or self.last is None
            or not 0 < ts - self.last <= 0.35
            or self.active != active
            or d["camera_shift"] > 0.22
        ):
            self.crossings.clear()
        prior = super().step(ts, d, alerts, threshold, reset)
        d.pop("selective", None)
        d["junction"] = True
        if d["camera_shift"] > 0.22:
            return prior
        other = [a for a in prior if a["kind"] != COLLISION]
        scores = []
        for a in prior:
            if a["kind"] == COLLISION:
                candidate = dict(a, junction=True)
                candidate.pop("selective", None)
                scores.append((candidate["evidence"], candidate))
        if not active:
            lost = {t["id"] for t in d["image_tracks"] if t.get("reacquired")}
            scores.extend(self.cross(ts, alerts, threshold, lost))
        if not scores:
            return other
        scores.sort(key=lambda z: -z[0])
        score, best = scores[0]
        ids = set(best["image_ids"])
        if any(
            score - q < 0.15
            and ids != set(s["image_ids"])
            and (ids.intersection(s["image_ids"]) or dist(best["point"], s["point"]) < 0.065)
            for q, s in scores[1:]
        ):
            return other
        return [*other, best]

    def cross(self, ts, alerts, threshold, lost):
        observed = {}
        for a in alerts:
            if a["kind"] != COLLISION or not transverse(a):
                continue
            key = tuple(sorted(a["image_ids"]))
            if lost.intersection(key) or len(key) != 2 or key[0] == key[1]:
                continue
            old = self.crossings.get(key)
            same = bool(old and 0 < ts - old[0] <= 0.28 and dist(old[1], a["point"]) < 0.08)
            hidden = a.get("bridged_ids", ())
            if hidden and (not same or len(hidden) != 1 or hidden[0] not in key):
                continue
            g = a["geometry"]
            if not hidden:
                observed[key] = (ts, a["point"])
            fast = (
                not hidden
                and g["closing"] > 1.45
                and g["persistence"] >= 0.16
                and g["miss_widths"] < 0.48
                and a.get("pair_quality", 0) > 1.3
            )
            if not same and not fast:
                continue
            value = a.get("pair_quality", 0) + 0.35 * same - 0.35 * bool(hidden)
            if value >= 0.45 + max(0.0, threshold - 1.5):
                yield value, dict(a, junction=True, transverse=True, repeated=same, evidence=value)
        self.crossings = observed
