"""Causal verification of a contact and its two image tracks."""

from collections import deque
from math import dist, hypot

from .participants import _overlap, rank


def axis(pair):
    """Normalized center separation and heading compatibility, independent of ID order."""
    a, b = pair["participant_boxes"]
    dx, dy = [
        abs(a[i] + a[i + 2] - b[i] - b[i + 2]) / max(1e-6, a[i + 2] - a[i] + b[i + 2] - b[i])
        for i in (0, 1)
    ]
    following = pair["heading_cosine"] >= 0.82 or pair["slower_speed"] <= 0.24
    return dx, dy, hypot(dx, dy), _overlap(a, b), following


class Evidence:
    def __init__(self):
        self.history = deque(maxlen=10)

    def step(self, ts, details, samples, peaks):
        if self.history and not 0 < ts - self.history[-1][0] <= 0.35:
            self.history.clear()
        while self.history and ts - self.history[0][0] > 0.55:
            self.history.popleft()
        pairs = details["image_pairs"]
        tracks = details["image_tracks"]
        state = {}
        context = [details["camera_shift"], details["background_activity"], len(tracks)]

        def local(point):
            near = [s for s in samples if dist(s["point"], point) <= 0.09]
            peak = max(near, key=lambda s: s["support"], default={})
            nearby = [a for a in peaks if dist(a["point"], point) <= 0.09]
            prev = [s for _, _, old in self.history for s in old if dist(s["point"], point) <= 0.09]
            return context + [
                len(near),
                peak.get("support", -8),
                peak.get("margin", -8),
                peak.get("counterflow", 0),
                max((a["logit"] for a in nearby), default=-6),
                max((a.get("braking_rank", -6) for a in nearby), default=-6),
                len(prev),
                max((v["support"] for v in prev), default=-8),
                max((v["counterflow"] for v in prev), default=0),
            ]

        rows = []
        for p in pairs:
            key = tuple(sorted(p["image_ids"]))
            dx, dy, sep, overlap, following = axis(p)
            past = [(ts - t, s[key]) for t, s, _ in self.history if key in s]
            g = p["geometry"]
            state[key] = (sep, p["point"], g["closing"], p["evidence"])
            # Compare separation over time, not just the current extrapolation.
            drop = past[0][1][0] - sep if past else 0
            deviation = min((dist(point, p["point"]) for _, (_, point, _, _) in past), default=0.25)
            support = max((v[3] for _, v in past), default=-6)
            values = local(p["point"]) + [
                dx,
                dy,
                sep,
                overlap,
                following,
                len(past),
                drop,
                deviation,
                support,
                p["evidence"],
                p["heading_cosine"],
                p["slower_speed"],
                p["approach_history_s"],
                bool(p["bridged_ids"]),
                g["crossing"],
                g["miss_widths"],
                g["alignment"],
                g["closing"],
                g["size_ratio"],
                g["persistence"],
                g["drift"],
                g["residual"],
                g["approach_s"],
            ]
            rows.append((p, values))
        motions = []
        centers = [
            ((t["box"][0] + t["box"][2]) / 2, (t["box"][1] + t["box"][3]) / 2) for t in tracks
        ]
        for s in samples:
            point = s["point"]
            nearby = [p for p in pairs if dist(p["point"], point) < 0.1]
            radii = sorted(dist(point, c) for c in centers)
            motions.append(
                (
                    s,
                    local(point)
                    + [
                        s["margin"],
                        s["support"],
                        s["convergence"],
                        s["counterflow"],
                        s["prior"],
                        len(nearby),
                        max((p["evidence"] for p in nearby), default=-6),
                        max((p["geometry"]["closing"] for p in nearby), default=0),
                        *(radii + [1, 1])[:2],
                    ],
                )
            )
        self.history.append((ts, state, samples))
        return rows, motions


def candidates(rows, shift, offset):
    """Only a consistent, unambiguous ID pair can introduce an additional alarm."""
    if shift > 0.28:
        return []
    choices = []
    for p, values in rows:
        g = p["geometry"]
        _dx, _dy, sep, overlap, following = axis(p)
        margin = p["contact_margin"]
        if not (
            g["crossing"]
            and g["closing"] >= 0.7
            and g["alignment"] >= 0.78
            and g["approach_s"] <= 1.35
            and g["residual"] < 0.45
            and g["size_ratio"] >= 0.10
            and g["persistence"] >= 0.08
            and g["drift"] < 0.065
            and len(set(p["image_ids"])) == 2
        ):
            continue
        if len(p["bridged_ids"]) > 1 or (
            p["bridged_ids"] and (g["persistence"] < 0.15 or g["residual"] > 0.3)
        ):
            continue
        if following and (g["miss_widths"] > 0.52 or g["alignment"] < 0.88 or p["gap_drop"] < 0.10):
            continue
        if not following and g["miss_widths"] > 0.78:
            continue
        if sep < 0.45 or overlap > 0.84:
            continue
        quality = (
            margin
            + 0.35 * min(1.0, p["gap_drop"])
            - 0.45 * g["miss_widths"]
            - 0.35 * bool(p["bridged_ids"])
        )
        if quality >= (1.0 if following else 1.45) + offset:
            choices.append((quality, p))
    choices.sort(key=lambda t: -t[0])
    return [
        (q, p)
        for q, p in choices
        if not any(
            other is not p
            and s >= q - 0.25
            and (
                set(other["image_ids"]).intersection(p["image_ids"])
                or dist(other["point"], p["point"]) < 0.06
            )
            for s, other in choices
        )
    ]


class Attribution:
    def __init__(self):
        import json
        from pathlib import Path

        self.models = json.loads(Path(__file__).with_suffix(".json").read_text())
        self.features = Evidence()
        self.recent = {}

    def step(self, ts, details, samples, peaks, threshold, reset=False):
        from .alerts import COLLISION
        from .encounter import resolve

        if reset:
            self.features = Evidence()
            self.recent.clear()
        self.recent = {k: v for k, v in self.recent.items() if 0 < ts - v[0] <= 0.28}
        rows, motions = self.features.step(ts, details, samples, peaks)
        for p, x in rows:
            p["contact_margin"] = rank(self.models[0], x)
            p["gap_drop"] = x[18]
            p["following"] = bool(x[16])
            key = tuple(sorted(p["image_ids"]))
            g = p["geometry"]
            if (
                not p["bridged_ids"]
                and g["crossing"]
                and g["alignment"] >= 0.82
                and g["persistence"] >= 0.08
                and g["miss_widths"] < 0.6
                and p["gap_drop"] > 0.08
                and p["contact_margin"] > 0.15
            ):
                self.recent[key] = (ts, p)
        for s, x in motions:
            s["contact_margin"] = rank(self.models[1], x)
        alerts = resolve([], details, samples, threshold)
        output = []
        offset = threshold - 1.5
        used = set()
        # Keep the original location and score of a corroborated alert.
        # A spatially coincident secondary candidate cannot replace it.
        for a in alerts:
            if a["source"] == "image_pair":
                if a["contact_margin"] < -0.60:
                    continue
                used.update(a["image_ids"])
            else:
                sample = next(s for s in samples if a["point"] == s["point"])
                if sample["contact_margin"] < 1.4:
                    continue
                a["contact_margin"] = sample["contact_margin"]
            output.append(a)
        for q, p in candidates(rows, details["camera_shift"], max(0, offset) * 0.45):
            if used.intersection(p["image_ids"]) or any(
                dist(p["point"], a["point"]) < 0.06 for a in output
            ):
                continue
            # When only one stream of motion is visible, require an independent
            # local change or a short, rapid approach to a stationary object.
            g = p["geometry"]
            supported = any(
                dist(p["point"], s["point"]) < 0.09 and s["contact_margin"] > 0.45 for s in samples
            )
            fast_stop = (
                p["slower_speed"] < 0.24
                and g["closing"] > 2.0
                and g["approach_s"] < 0.65
                and g["persistence"] >= 0.15
                and g["miss_widths"] < 0.23
                and p["gap_drop"] > 0.32
            )
            if not supported and not fast_stop and not p.get("cross_traffic"):
                continue
            output.append(
                dict(
                    p,
                    kind=COLLISION,
                    source="image_pair",
                    horizon_s=1.5,
                    confirmed=True,
                    pair_quality=q,
                    pair_evidence=p["evidence"],
                    evidence=p["evidence"],
                    temporal_contact=True,
                )
            )
            used.update(p["image_ids"])
        # A strong local signature may recover a warning before two IDs can
        # be established. Do not assign the nearest vehicle by default.
        for s, x in motions:
            if not s["prior"] or details["camera_shift"] > 0.20 or s["support"] < 0.45:
                continue
            if s["contact_margin"] < 2.3 + max(0, offset) or s["counterflow"] < 0.4:
                continue
            if any(dist(s["point"], v["point"]) < 0.06 for v in output):
                continue
            output.append(
                {
                    "kind": COLLISION,
                    "source": "localized_motion",
                    "ids": (),
                    "point": s["point"],
                    "contact_margin": s["contact_margin"],
                    "horizon_s": 1.3,
                    "evidence": s["contact_margin"],
                    "local_support": s["support"],
                    "temporal_contact": True,
                }
            )
        if details["camera_shift"] <= 0.20:
            for event in output:
                if event["source"] == "localized_motion":
                    self.attach(event, details["image_tracks"], used, ts)
        return output

    def attach(self, event, tracks, used, ts):
        """A recent contact can explain a motion alarm during partial occlusion."""
        live = {t["id"]: t for t in tracks}
        choices = []
        for key, (time, p) in self.recent.items():
            if used.intersection(key) or not all(i in live for i in key):
                continue
            if not 0 <= ts - time <= 0.28 or dist(event["point"], p["point"]) > 0.067:
                continue
            ids = p["image_ids"]
            bridged = tuple(i for i in ids if live[i].get("bridged"))
            if len(bridged) > 1 or any(live[i].get("reacquired") for i in ids):
                continue
            boxes = [live[i]["box"] for i in ids]
            _, _, sep, overlap, _ = axis(dict(p, participant_boxes=boxes))
            if not 0.36 <= sep <= 1.65 or overlap > 0.86:
                continue
            if not bridged and not overlap and ts > time:
                continue
            point = event["point"]
            if any(
                dist(point, ((x + u) / 2, (y + v) / 2)) > 0.04 + 0.95 * hypot(u - x, v - y)
                for x, y, u, v in boxes
            ):
                continue
            choices.append(
                (
                    p["contact_margin"] - 12 * dist(point, p["point"]) - 2 * (ts - time),
                    ids,
                    boxes,
                    bridged,
                    time,
                )
            )
        choices.sort(key=lambda item: -item[0])
        if (
            not choices
            or choices[0][0] < 0.1
            or len(choices) > 1
            and choices[0][0] - choices[1][0] < 0.35
        ):
            return
        quality, ids, boxes, bridged, time = choices[0]
        used.update(ids)
        event.update(
            source="image_pair",
            image_ids=ids,
            participant_boxes=boxes,
            bridged_ids=bridged,
            pair_age_s=ts - time,
            pair_quality=quality,
            confirmed=True,
            ids=(),
        )
