"""Separate review candidates from notifications on fixed traffic cameras."""

from .alerts import COLLISION
from .foresight import Foresight


def direct_pair(a):
    ids = a.get("image_ids", ())
    return len(ids) == 2 and ids[0] != ids[1] and not a.get("bridged_ids")


def crossing(a):
    """Permit repeated transverse evidence before a straight-road queue fills."""
    g = a.get("geometry", {})
    return (
        a.get("transverse")
        and a.get("repeated")
        and direct_pair(a)
        and g.get("crossing")
        and g.get("persistence", 0) >= 0.2
        and g.get("closing", 0) > 0.85
        and g.get("miss_widths", 2) < 0.8
        and g.get("alignment", 0) > 0.6
        and a.get("gap_drop", 0) > 0.15
    )


def select(review, path, raw):
    """At most one collision report. Keep other alert kinds intact."""
    other = [a for a in review if a["kind"] != COLLISION]
    for a in review:
        if a["kind"] != COLLISION:
            continue
        if "trigger_margin" not in a:
            return [*other, dict(a, screen_basis="road")]
        if direct_pair(a) and a["alert_grade"] == "verified":
            return [*other, dict(a, screen_basis="verified")]
    for a in path:
        if (
            a["kind"] == COLLISION
            and "path_adjustment" in a
            and direct_pair(a)
            and a["evidence"] >= 0.75
        ):
            return [*other, dict(a, screen_basis="path")]
    for a in review:
        if (
            a["kind"] == COLLISION
            and direct_pair(a)
            and a.get("trigger_margin", 0) >= 3.5
            and a.get("projected_miss", 2) <= 0.7
        ):
            return [*other, dict(a, screen_basis="turn")]
    for a in raw:
        if a["kind"] == COLLISION and crossing(a):
            return [*other, dict(a, screen_basis="transverse")]
    return other


class Screen:
    """Share detections and tracks. Each ranker owns its history and cooldowns."""

    def __init__(self, verified_only):
        self.review = Foresight(verified_only, continuity=True)
        self.path = Foresight(verified_only, check_paths=True)

    def step(self, ts, d, alerts, threshold, reset=False):
        # Only path-checked circulating proposals can enter the second vote.
        # Advance both histories across scene boundaries so neither reuses a stale pair.
        d["_path_vote"] = self.path.step(ts, dict(d), list(alerts), threshold, reset)
        return self.review.step(ts, d, alerts, threshold, reset)

    @staticmethod
    def finish(details, review, raw):
        path = details.pop("_path_vote", ())
        details["screen"] = True
        details["review_pairs"] = [a for a in review if a["kind"] == COLLISION]
        return select(review, path, raw)
