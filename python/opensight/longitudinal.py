"""Validate vehicle histories before asking Rust for a rear contact estimate."""

from collections import deque
from math import dist, hypot

from .alerts import impact_point

VEHICLES = {"car", "truck", "bus", "motorcycle"}


class Longitudinal:
    """Missing observations may preserve identity but cannot confirm an event."""

    def __init__(self, fps):
        self.interval = 1 / fps
        self.history = {}
        self.pairs = {}
        self.braking = {}

    def step(self, frame, live, boxes, plane, size, ts):
        if plane is None:
            self.history.clear()
            self.braking.clear()
            self.pairs.clear()
            return [], []
        tracks = {s[0]: s for s in frame.tracks}
        self.history = {
            k: q
            for k, q in self.history.items()
            if k in tracks and 0 < ts - q[-1][0] <= self.interval + 0.2
        }
        eligible = {}
        mobile = set()
        braking = {}
        events = []
        for k, j in live.items():
            box = boxes[j]
            if box.label not in VEHICLES:
                self.history.pop(k, None)
                continue
            s = tracks[k]
            q = self.history.setdefault(k, deque(maxlen=64))
            if q:
                t, last, _, label = q[-1]
                dt = ts - t
                expected = (last[1] + last[3] * dt, last[2] + last[4] * dt)
                if label != box.label or dist(s[1:3], expected) > 1.0 + dt * 4:
                    q.clear()
            q.append((ts, s, box.center, box.label))
            while ts - q[0][0] > 0.46:
                q.popleft()
            t, prior, center, _ = q[0]
            dt = ts - t
            if dt < 0.26 or len(q) < 4:
                continue
            eligible[k] = 0.0
            l, t0, r, b = box.xyxy
            if (
                hypot(
                    (box.center[0] - center[0]) / max(1, r - l),
                    (box.center[1] - center[1]) / max(1, b - t0),
                )
                < 0.18
            ):
                continue
            mobile.add(k)
            v = hypot(*prior[3:5])
            w = hypot(*s[3:5])
            if v < 5 or v > 50 or (w > 1 and prior[3] * s[3] + prior[4] * s[4] < 0.96 * v * w):
                continue
            drop = v - w
            decel = drop / dt
            if not (4.0 <= decel <= 12 and drop >= 1.8 and dt >= 0.35):
                continue
            middle, mid, _, _ = min(q, key=lambda a: abs(a[0] - (ts - dt * 0.5)))
            if not t < middle < ts:
                continue
            first = dist(prior[1:3], mid[1:3]) / (middle - t)
            last = dist(mid[1:3], s[1:3]) / (ts - middle)
            # Require observed displacement to slow down as well as filtered velocity.
            if first - last < 0.3 * drop or abs(first - v) > drop or abs(last - w) > drop:
                continue
            # A step in depth or an ID switch rarely gives a consistent intermediate speed.
            if w + 0.15 * drop <= hypot(*mid[3:5]) <= v - 0.15 * drop:
                braking[k] = self.braking.get(k, ts)
                if ts - braking[k] >= 0.12:
                    eligible[k] = min(decel, 10.0)
                    events.append({"kind": "hard_braking", "ids": (k,), "deceleration_mps2": decel})
        self.braking = braking
        observed = {}
        confirmed = []
        for follower, lead, ttc, gap, closing, x, z in frame.rear_conflicts(eligible):
            if follower not in mobile:
                continue
            key = follower, lead
            # The Rust point already includes stop-limited deceleration.
            at = (0, x, z, 0.0, 0.0)
            point = impact_point(plane, at, at, 0, [boxes[live[i]] for i in key], size)
            if point is None:
                continue
            observed[key] = (ts, ttc, gap, False)
            if key not in self.pairs:
                continue
            last, eta, clearance, missed = self.pairs[key]
            elapsed = ts - last
            if (
                not 0 < elapsed <= self.interval + 0.2
                or abs(eta - elapsed - ttc) > 0.4
                or gap > clearance + 0.2
            ):
                continue
            confirmed.append(
                {
                    "ids": key,
                    "point": point,
                    "ttc": ttc,
                    "gap_m": gap,
                    "closing_mps": closing,
                    "lead_brake_mps2": eligible[lead],
                    "reacquired": missed,
                }
            )
        for key, value in self.pairs.items():
            if (
                not all(i in live for i in key)
                and all(i in self.history for i in key)
                and 0 < ts - value[0] <= 0.2
            ):
                observed[key] = (*value[:3], True)
        self.pairs = observed
        return confirmed, events


def associate(peaks, pairs):
    """Match each peak to the closest unused contact, strongest peak first."""
    unused = list(pairs)
    for peak in sorted(peaks, key=lambda p: -p["score"]):
        if not unused or "braking_rank" not in peak:
            continue
        nearest = min(unused, key=lambda pair: dist(peak["point"], pair["point"]))
        if dist(peak["point"], nearest["point"]) <= 0.065:
            peak["rear_pair"] = nearest
            unused.remove(nearest)


def corroborate(peak, config, supported, opposed, persistent):
    from .alerts import COLLISION

    score = peak["score"]
    margin = peak["braking_rank"]
    recent = margin + 0.5 * peak["braking_rank_prior"]
    flow = min(3.0, peak.get("convergence", 0.0))
    rank = 0.6 * recent + score + 0.25 * peak["prior"] + 0.5 * flow
    rear = peak.get("rear_pair")
    # A stop-limited contact following a measured brake needs less closing speed.
    closing = rear and (rear["closing_mps"] >= config.alert_closing or rear["lead_brake_mps2"] >= 4)
    confirmed = (
        closing
        and margin >= -0.5
        and score >= 0.5 * config.motion_threshold
        and peak["prior"] >= 0.25
    )
    strong = margin > 0 and (supported or opposed or persistent)
    local = margin > 0 and rank >= 7.5 and score >= config.motion_threshold and peak["prior"] >= 0.5
    if peak.get("road_verification"):
        # Highway-trained verifier. Require sustained support even when a single
        # motion response is strong. The extra closing route still needs a live pair.
        confirmed = (
            closing
            and margin >= 0.5
            and score >= 0.35 * config.motion_threshold
            and peak["prior"] >= 0.25
            and recent >= 0.5
        )
        strong = margin >= 0.5 and recent > 0 and (supported or opposed or persistent)
        local = (
            margin > 0
            and peak["prior"] >= 0.25
            and score >= 0.35 * config.motion_threshold
            and (rank >= 6.75 or recent + flow >= 7.0)
        )
    if not (confirmed or strong or local):
        return None
    event = dict(
        peak, kind=COLLISION, ids=(), source="motion+verification", horizon_s=1.3, evidence=rank
    )
    if confirmed:
        event.update(ids=rear["ids"], source="motion+rear", ttc=rear["ttc"])
    elif supported:
        pair = peak["pair"]
        event.update(ids=pair["ids"], source="motion+social")
        if pair["ttc"] is not None:
            event["ttc"] = pair["ttc"]
    elif opposed:
        event.update(source="motion+flow")
    return event
