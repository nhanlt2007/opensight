"""Opt-in anticipatory warnings with independently traceable pair evidence."""

import json
from functools import lru_cache
from math import dist
from pathlib import Path

from ._core import Forest
from .advance import eligible
from .alerts import COLLISION
from .anticipation import Anticipate
from .approach_history import features, incoming
from .persistence import Persistence, rank_pair


@lru_cache(maxsize=2)
def forecast_model(name="forecast"):
    obj = json.loads(Path(__file__).with_name(name + ".json").read_text())
    return Forest(obj["bias"], [[tuple(node) for node in tree] for tree in obj["trees"]])


def support(v, prior, hidden):
    """Require a measured incoming path even when this is the first pair proposal."""
    gap, rate, _, miss, cosine, ratio = v[:6]
    if not eligible(v) or gap >= 3.2 or miss >= 1.55 or rate <= 0.2 or ratio <= 0.12:
        return None
    if cosine > 0.9 and max(rate, v[53]) < 0.38:
        return None
    if hidden and (
        not prior
        or prior[2] < -0.5
        or gap >= prior[3]
        or miss >= 0.9
        or v[21] < 2
        or v[22] < 0.1
        or v[24] >= 0.10
    ):
        return None
    # Extra evidence from shrinking separation and a prior intercept in
    # units of vehicle widths. Neither alone can override a model veto.
    closing = min(1.0, max(0.0, v[53]))
    stable = bool(prior and gap < prior[3] and v[22] > 0.08 and v[24] < 0.12)
    return 0.25 * stable + 0.25 * closing - 0.25 * miss - 0.65 * bool(hidden)


def path_margin(v, hidden):
    """Adjust a circulating proposal in units of the Foresight ranking score."""
    gap, _, _, miss, cosine, ratio = v[:6]
    # The projected offsets use the mean width and height of the two boxes.
    # Outside the unit ellipse, centre trajectories lack close-contact support.
    if miss > 1.0:
        return None
    alignment = min(1.0, max(0.0, v[28]))
    # For a close follower, braking can precede a large change in closing speed.
    # Only observed pairs qualify. Never infer braking from an occlusion bridge.
    braking = (
        not hidden
        and v[21] >= 2
        and gap < 1.65
        and cosine > 0.85
        and ratio > 0.65
        and miss < 0.8
        and v[53] > 0.20
        and v[14] > 0.20
    )
    return alignment + ratio - miss - 8.0 * v[36] + 2.0 * braking - 2.8


def balance_margin(v, hidden, local, evidence):
    """Blend the hard-negative forest with the original temporal score."""
    # Empirical calibration on circulating approaches. Bound the historical
    # miss term and charge a separate penalty for any missing observation.
    old_miss, scale_ratio = min(2.0, v[42]), v[5]
    return 0.9 * (local - evidence) + 0.5 * (old_miss - scale_ratio) - 0.65 * (1 + bool(hidden))


class Foresight(Persistence):
    """Revisit earlier approach trajectories before a second positive vote."""

    def __init__(self, verified_only=False, *, check_paths=False, continuity=False, balance=False):
        super().__init__()
        self.verified_only = verified_only
        self.balance = forecast_model("balance") if balance else None
        continuity = continuity or balance
        if continuity and check_paths:
            raise ValueError("Choose continuity or path checks")
        self.continuity = continuity
        self.check_paths = check_paths
        self.forecast = forecast_model()

    def candidates(self, ts, d, rows, offset):
        if not self.active:
            best, choices = super().candidates(ts, d, rows, offset)
            if best or self.ambiguous or not d["circulating"]:
                return best, choices
            # At a low scene margin only accept one fast, well-localized
            # crossing for which the two ordinary-traffic rankers agree.
            crosses = []
            for pair, v in rows:
                if pair["bridged_ids"] or not incoming(ts, {}, pair, v):
                    continue
                if not (
                    v[0] < 2.2
                    and v[1] > 0.9
                    and v[3] < 0.5
                    and -0.9 < v[4] < 0.8
                    and v[5] > 0.3
                    and v[11] > 0.2
                    and v[21] >= 2
                    and v[22] > 0.25
                    and v[24] < 0.1
                    and v[53] > 0.7
                ):
                    continue
                margin = min(self.model.score(v), self.arc.score(v))
                if margin >= offset:
                    crosses.append((margin, dict(pair, crossing=True, alert_grade="early"), False))
            return (crosses[0] if len(crosses) == 1 else None), []
        self.ambiguous = False
        current = {}
        proposals = []
        for pair, v in rows:
            identity = incoming(ts, self.previous, pair, v)
            if not identity:
                continue
            ids, prior = identity
            hidden = pair["bridged_ids"]
            point = pair["point"]
            if not hidden:
                current[ids] = (ts, tuple(point), float("-inf"), v[0], tuple(v))
            elif self.continuity and prior:
                # Retain the original timestamp, point and direct measurements.
                # incoming() bounds the gap even for consecutive flow bridges.
                current[ids] = prior
            bonus = support(v, prior, hidden)
            if bonus is None:
                continue
            control = self.model.score(v)
            arc = self.arc.score(v)
            margin = 0.6 * control + 0.4 * arc
            if not hidden:
                current[ids] = (ts, tuple(point), margin, v[0], tuple(v))
            forecast = self.forecast.score(features(ts, v, prior))
            evidence = 0.75 * forecast + 0.25 * margin + bonus
            confirmed = rank_pair(v, margin, prior, hidden)
            strict = (
                not hidden
                and confirmed is not None
                and confirmed >= 0.5 + offset
                and min(arc, control) >= 0
                and forecast >= 0
                and prior[2] >= 0
            )
            score = evidence + 2.75
            if self.continuity:
                from .continuity import maneuver_margin, pair_priority

                if self.balance is not None:
                    adjustment = balance_margin(v, hidden, self.balance.score(v), evidence)
                else:
                    adjustment = maneuver_margin(v, hidden)
                score += adjustment
            if score < offset:
                continue
            if self.check_paths:
                adjustment = path_margin(v, hidden)
                if adjustment is None or score + adjustment < offset:
                    continue
                score += adjustment
            event = dict(
                pair,
                repeated=bool(prior),
                arc_margin=arc,
                control_margin=control,
                forecast_margin=forecast,
                motion_support=bonus,
                alert_grade="verified" if strict else "early",
            )
            if self.check_paths:
                event.update(path_adjustment=adjustment, projected_miss=v[3])
            if self.continuity:
                event.update(
                    maneuver_adjustment=adjustment, projected_miss=v[3], trigger_margin=score
                )
                score = pair_priority(score, v)
            proposals.append((score, event, False))
        self.previous = current
        if not proposals:
            return None, []
        proposals.sort(key=lambda row: -row[0])
        score, best, _ = proposals[0]
        if any(
            score - value < (0.15 * score if self.continuity else 0.15)
            and (
                set(best["image_ids"]).intersection(other["image_ids"])
                or dist(best["point"], other["point"]) < 0.065
            )
            for value, other, _ in proposals[1:]
        ):
            self.ambiguous = True
            return None, []
        return proposals[0], []

    def step(self, ts, d, alerts, threshold, reset=False):
        out = Anticipate.step(self, ts, d, alerts, threshold, reset)
        d.pop("anticipate", None)
        d["foresight"] = True
        if self.check_paths:
            d["check_paths"] = True
        for a in out:
            if a["kind"] == COLLISION:
                a.pop("anticipate", None)
                a["foresight"] = True
                if a["alert_grade"] == "early":
                    a["confirmed"] = False
        return out
