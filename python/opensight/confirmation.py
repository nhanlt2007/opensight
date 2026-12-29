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
