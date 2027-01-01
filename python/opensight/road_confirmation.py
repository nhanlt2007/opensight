"""Optional causal confirmation outside the circulating-traffic ranker."""

from collections import deque
from math import dist, isfinite

from .alerts import COLLISION


class RoadConfirmation:
    """Require stationary contact evidence for straight-road alerts from Foresight."""

    def __init__(self):
        self.history = {}
        self.last = None
        self.generation = None

    def apply(self, report):
        ts = report["time_s"]
        active = report.get("circulating", False) and report.get("circulation_margin", 0) >= 0.55
        if (
            self.generation != report["generation"]
            or self.last is None
            or not 0 < ts - self.last <= 0.35
            or report.get("camera_shift", 0) > 0.22
            or active
        ):
            self.history.clear()
        self.last = ts
        self.generation = report["generation"]
        report["confirm_road"] = True
        for key, q in list(self.history.items()):
            while q and ts - q[0][0] > 0.5 + 1e-5:
                q.popleft()
            if not q:
                del self.history[key]
        out = []
        seen = set()
        for a in report["alerts"]:
            if a["kind"] != COLLISION or not a.get("foresight") or active or a.get("crossing"):
                out.append(a)
                continue
            ids = tuple(sorted(a.get("image_ids", ())))
            point = a.get("point", ())
            if (
                len(ids) != 2
                or ids[0] == ids[1]
                or ids in seen
                or a.get("bridged_ids")
                or len(point) != 2
                or not all(isfinite(x) and 0 <= x <= 1 for x in point)
            ):
                continue
            seen.add(ids)
            q = self.history.setdefault(ids, deque(maxlen=64))
            if any(dist(point, p) > 0.06 for _, p in q):
                q.clear()
            q.append((ts, tuple(point)))
            span = ts - q[0][0]
            if len(q) >= 4 and span >= 0.30 - 1e-5:
                out.append(dict(a, confirmation_samples=len(q), confirmation_span_s=span))
        report["alerts"] = out
