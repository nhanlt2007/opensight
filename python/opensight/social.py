"""Fixed-camera interaction evidence. No synthetic depth or inferred TTC on missing geometry."""

from collections import deque
from dataclasses import dataclass
from math import dist, isfinite

from .alerts import impact_point


@dataclass(frozen=True)
class SocialConfig:
    enabled: bool = True
    min_closing: float = 1.5
    queue_speed: float = 0.8
    margin: float = 1.5
    threshold: float = 0.48

    alert_closing: float = 4.5
    alert_risk: float = 0.68
    motion_threshold: float = 1.5
    flow_threshold: float = 2.5
    weak_support: float = 0.70
    corroborated_threshold: float = 2.75
    standalone_threshold: float = 3.8

    def __post_init__(self):
        values = (
            self.min_closing,
            self.queue_speed,
            self.threshold,
            self.margin,
            self.alert_closing,
            self.alert_risk,
            self.motion_threshold,
            self.flow_threshold,
            self.weak_support,
            self.corroborated_threshold,
            self.standalone_threshold,
        )
        if type(self.enabled) is not bool or not all(
            type(x) in (float, int) and isfinite(x) for x in values
        ):
            raise ValueError("Expect a boolean switch and finite numeric settings")
        if not (
            0 <= self.queue_speed <= 10
            and 0 < self.min_closing <= 100
            and 0 <= self.threshold <= 1
            and 0 <= self.margin <= 5
            and 0 < self.alert_closing <= 100
            and 0 <= self.alert_risk <= 1
            and 0 < self.motion_threshold <= self.standalone_threshold
            and 0.45 <= self.weak_support <= 1
            and self.corroborated_threshold > 0
            and self.flow_threshold > 0
        ):
            raise ValueError("Invalid social risk thresholds")

    def apply(self, tracker):
        tracker.configure_social(
            enabled=self.enabled,
            min_closing=self.min_closing,
            queue_speed=self.queue_speed,
            margin=self.margin,
            threshold=self.threshold,
        )


def project_pairs(frame, live, age, plane, boxes, size, fps):
    if plane is None:
        return []
    tracks = {s[0]: s for s in frame.tracks}
    out = []
    for a, b, eta, risk, fx, fz, closing, cosine, contact in frame.social:
        if a not in live or b not in live or min(age[a], age[b]) < max(3, round(0.16 * fps)):
            continue
        # Never attach an entry time to near misses or already overlapping bodies.
        ttc = contact if contact is not None and 0.03 < contact < 1.5 else None
        point = impact_point(
            plane, tracks[a], tracks[b], ttc or eta, [boxes[live[a]], boxes[live[b]]], size
        )
        if point is not None:
            out.append(
                {
                    "ids": (a, b),
                    "point": point,
                    "eta_s": eta,
                    "risk": risk,
                    "force_xz": (fx, fz),
                    "closing_mps": closing,
                    "heading_cos": cosine,
                    "ttc": ttc,
                }
            )
    return out


class PairEvidence:
    """Associate the causal motion maximum with nearby recent pair forecasts."""

    def __init__(self):
        self.samples = deque(maxlen=4096)
        self.previous = deque(maxlen=128)

    def update(self, ts, peaks, pairs, live):
        for history in self.previous, self.samples:
            while history and not 0 <= ts - history[0][0] <= 0.3:
                history.popleft()
        self.samples.extend((ts, p) for p in pairs)
        for peak in peaks:
            at = peak["point"]
            past = [
                score
                for time, point, score in self.previous
                if 0.04 <= ts - time <= 0.30 and dist(point, at) <= 0.065
            ]
            peak["prior"] = max(past, default=0.0)
            best = None
            confidence = 0.0
            for time, p in self.samples:
                if not all(i in live for i in p["ids"]):
                    continue
                delay = ts - time
                if delay > 0.15 or delay >= p["eta_s"]:
                    continue
                error = dist(at, p["point"])
                if error > 0.08:
                    continue
                score = p["risk"] * (1.0 - 0.25 * error / 0.08) * (1.0 - delay)
                if score > confidence:
                    best = dict(p)
                    best["eta_s"] -= delay
                    if p["ttc"] is not None:
                        best["ttc"] = p["ttc"] - delay if p["ttc"] > delay + 0.03 else None
                    confidence = score
            if best:
                peak["pair"] = best
                peak["support"] = confidence
        self.previous.extend((ts, p["point"], p["score"]) for p in peaks)
