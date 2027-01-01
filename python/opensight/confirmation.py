"""Optional event confirmation for fixed-camera guard notifications."""

from collections import deque

from .alerts import COLLISION


class PairConfirmation:
    """Count unique report times, never simultaneous duplicate candidates."""

    def __init__(self):
        self.history = {}
        self.last = None
        self.generation = None

    def filter(self, ts, alerts, generation=0):
        if (
            generation != self.generation
            or self.last is not None
            and not 0 < ts - self.last <= 0.35
        ):
            self.history.clear()
        self.generation = generation
        self.last = ts
        for key, q in list(self.history.items()):
            while q and ts - q[0][0] > 0.4 + 1e-9:
                q.popleft()
            if not q:
                del self.history[key]
        output = []
        seen = set()
        for alert in alerts:
            if alert["kind"] != COLLISION:
                output.append(alert)
                continue
            ids = tuple(sorted(alert.get("image_ids", ())))
            if len(ids) != 2 or ids[0] == ids[1] or ids in seen:
                continue
            seen.add(ids)
            q = self.history.setdefault(ids, deque(maxlen=64))
            q.append((ts, not alert.get("bridged_ids")))
            if len(q) >= 3 and ts - q[0][0] >= 0.16 - 1e-9 and sum(full for _, full in q) >= 2:
                output.append(
                    dict(alert, confirmation_samples=len(q), confirmation_span_s=ts - q[0][0])
                )
        return output

    def apply(self, row):
        row["confirm_pair"] = True
        row["alerts"] = self.filter(row["time_s"], row["alerts"], row["generation"])


class RepeatPair:
    """Require the same direct IDs on two different frames, before any delivery."""

    def __init__(self):
        self.history = deque(maxlen=128)
        self.last = None
        self.generation = None
        self.active = None

    def apply(self, report):
        from .screen import direct_pair

        ts = report["time_s"]
        active = report.get("circulating", False) and report.get("circulation_margin", 0) >= 0.55
        generation = report["generation"]
        if (
            self.last is None
            or not 0 < ts - self.last <= 0.35
            or generation != self.generation
            or active != self.active
            or report.get("camera_shift", 0) > 0.22
        ):
            self.history.clear()
        self.last, self.generation, self.active = ts, generation, active
        while self.history and ts - self.history[0][0] > 0.6 + 1e-9:
            self.history.popleft()
        eligible = {ids for t, ids in self.history if ts - t >= 0.04 - 1e-9}
        seen = set()
        for a in (*report["alerts"], *report.get("approach_pairs", ())):
            if a["kind"] == COLLISION and direct_pair(a):
                seen.add(tuple(sorted(a["image_ids"])))
        self.history.extend((ts, ids) for ids in sorted(seen))
        report["repeat_pair"] = True
        report["alerts"] = [
            a
            for a in report["alerts"]
            if a["kind"] != COLLISION
            or (direct_pair(a) and tuple(sorted(a["image_ids"])) in eligible)
        ]
