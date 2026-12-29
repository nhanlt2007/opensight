"""Rank a visible follower and leader for inspection, independent of alarm thresholds."""

import itertools
from collections import deque
from math import hypot

from .participants import _overlap
from .recovery import center


class ClosingPair:
    """Estimate longitudinal gaps using only previously observed box centers."""

    def __init__(self):
        self.history = deque(maxlen=24)
        self.last = None

    def step(self, ts, tracks, reset=False):
        if reset or self.last is None or not 0 < ts - self.last <= 0.35:
            self.history.clear()
        self.last = ts
        while self.history and ts - self.history[0][0] > 0.65:
            self.history.popleft()
        available = {r["id"]: r for r in tracks[:24] if not r.get("reacquired")}
        observed = {k: r["box"] for k, r in available.items() if not r.get("bridged")}
        self.history.append((ts, observed))
        if len(self.history) < 3:
            return None
        candidates = []
        for i, k in enumerate(available):
            for j in list(available)[:i]:
                a, b = available[k], available[j]
                if k not in observed and j not in observed:
                    continue
                p, q = a["box"], b["box"]
                w, h = (p[2] - p[0] + q[2] - q[0]) / 2, (p[3] - p[1] + q[3] - q[1]) / 2
                if min(w, h) < 0.009 or _overlap(p, q) > 0.78:
                    continue
                x, y = center(p)
                u, v = center(q)
                dx, dy = (u - x) / w, (v - y) / h
                gap = hypot(dx, dy)
                if not 0.45 < gap < 3.4:
                    continue
                m = (p[2] - p[0]) * (p[3] - p[1])
                n = (q[2] - q[0]) * (q[3] - q[1])
                if min(m, n) < 0.18 * max(m, n):
                    continue
                past = [(t, r[k], r[j]) for t, r in self.history if k in r and j in r]
                if len(past) < 3 or ts - past[-1][0] > 0.22:
                    continue
                t, first, second = past[0]
                dt = ts - t
                if dt < 0.14:
                    continue
                x0, y0 = center(first)
                u0, v0 = center(second)
                ax, ay = (x - x0) / w / dt, (y - y0) / h / dt
                bx, by = (u - u0) / w / dt, (v - v0) / h / dt
                closing = ((ax - bx) * dx + (ay - by) * dy) / gap
                miss = abs((ax - bx) * dy - (ay - by) * dx) / max(0.01, hypot(ax - bx, ay - by))
                if closing < 0.38 or miss > 0.83 or (gap - 0.8) / closing > 1.5:
                    continue
                along_a, along_b = (ax * dx + ay * dy) / gap, -(bx * dx + by * dy) / gap
                if max(along_a, along_b) < 0.42 or min(along_a, along_b) > 0.38:
                    continue
                follower, leader = (k, j) if along_a > along_b else (j, k)
                travel = (ax, ay) if follower == k else (bx, by)
                longitudinal = max(along_a, along_b) / max(0.01, hypot(*travel))
                if longitudinal < 0.75:
                    continue
                distances = []
                for _, l, r in past:
                    cx, cy = center(l)
                    ex, ey = center(r)
                    distances.append(hypot((cx - ex) / w, (cy - ey) / h))
                consistency = sum(l > r for l, r in itertools.pairwise(distances)) / (
                    len(distances) - 1
                )
                if consistency < 0.5 or distances[0] - gap < 0.13:
                    continue
                hidden = [t for t in (follower, leader) if t not in observed]
                score = (
                    longitudinal
                    + consistency
                    + min(closing, 4.0) * 0.3
                    - miss * 0.7
                    - gap * 0.35
                    - 0.25 * len(hidden)
                )
                candidates.append((score, follower, leader, hidden))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        score, k, j, hidden = candidates[0]
        if len(candidates) > 1 and candidates[1][0] >= score - 0.15:
            return None
        return {"follower": k, "leader": j, "bridged_ids": hidden, "score": score}
