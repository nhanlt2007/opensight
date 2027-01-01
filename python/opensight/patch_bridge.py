"""Recover a missing image ID from unoccluded texture after short partial overlap."""

from math import hypot

from .participants import _overlap, _velocity


class PatchBridge:
    """Keep only a recent directly measured patch per ID. Never refresh from a guess."""

    def __init__(self):
        self.samples = {}
        self.time = None
        self.shape = None

    def update(self, ts, gray, tracker, visible, rows, projected, inferred):
        import numpy as np

        from .visibility import _duplicate

        if self.shape != gray.shape or self.time is None or not 0 < ts - self.time <= 0.25:
            self.samples.clear()
        self.shape, self.time = gray.shape, ts
        h, w = gray.shape
        self.samples = {
            i: s for i, s in self.samples.items() if i in tracker.history and 0 <= ts - s[0] <= 0.4
        }
        blockers = []
        for i, j in visible.items():
            if i in projected:
                continue
            _, conf, *box = rows[j]
            blockers.append(box)
            if conf < 0.09:
                self.samples.pop(i, None)
                continue
            x, y, u, v = (round(c * size) for c, size in zip(box, (w, h, w, h)))
            if min(u - x, v - y) < 8 or x < 0 or y < 0 or u > w or v > h:
                self.samples.pop(i, None)
                continue
            self.samples[i] = (ts, gray[y:v, x:u].copy())
        if not blockers:
            return
        known = {r["id"] for r in inferred}
        candidates = []
        for i, (old, patch) in self.samples.items():
            if i in visible or i in known:
                continue
            q = tracker.history[i]
            if len(q) < 3 or old != q[-1][0] or old - q[0][0] < 0.12:
                continue
            _, x, y, a, b = q[-1]
            vx, vy = _velocity(q)
            dt = ts - old
            if min(a, b) <= 0 or hypot(vx * dt / a, vy * dt / b) > 0.9:
                continue
            u, v = x + dt * vx, y + dt * vy
            box = (u - a / 2, v - b / 2, u + a / 2, v + b / 2)
            overlap = max(_overlap(box, p) for p in blockers)
            if not 0.1 <= overlap <= 0.75 or min(box) < 0 or max(box) > 1:
                continue
            if any(_duplicate(box, r[2:]) for r in rows):
                continue
            # Match only pixels outside the predicted blocker mask. Use a small
            # displacement search and reject low texture or ambiguous peaks.
            ph, pw = patch.shape
            left, top = round(u * w - pw / 2), round(v * h - ph / 2)
            mask = np.ones_like(patch)
            for l, t, r, d in blockers:
                x1, y1 = max(0, int(l * w) - left - 1), max(0, int(t * h) - top - 1)
                x2, y2 = min(pw, round(r * w) - left + 1), min(ph, round(d * h) - top + 1)
                if x1 < x2 and y1 < y2:
                    mask[y1:y2, x1:x2] = 0
            hit = locate(gray, patch, mask, left, top)
            if hit is None:
                continue
            strength, x0, y0 = hit
            coords = (x0 / w, y0 / h, (x0 + pw) / w, (y0 + ph) / h)
            if any(_duplicate(coords, r[2:]) for r in rows):
                continue
            candidates.append((strength, i, coords))
        for score, i, box in sorted(candidates, reverse=True):
            if any(_duplicate(box, r["box"]) for r in inferred):
                continue
            inferred.append(
                {
                    "id": i,
                    "box": box,
                    "metric_id": None,
                    "focused": False,
                    "bridged": True,
                    "patch_score": score,
                    "reacquired": False,
                }
            )


def locate(gray, patch, mask, left, top):
    import cv2
    import numpy as np

    h, w = patch.shape
    if mask.sum() < 0.28 * patch.size or patch[mask > 0].std() < 10:
        return None
    dx, dy = min(12, round(w * 0.22)), min(12, round(h * 0.22))
    x, y = max(0, left - dx), max(0, top - dy)
    crop = gray[y : top + h + dy, x : left + w + dx]
    if crop.shape[0] < h or crop.shape[1] < w:
        return None
    scores = cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED, mask=mask)
    scores[~np.isfinite(scores)] = -1
    _, peak, _, (i, j) = cv2.minMaxLoc(scores)
    if peak < 0.68:
        return None
    radius = max(1, min(w, h) // 10)
    scores[max(0, j - radius) : j + radius + 1, max(0, i - radius) : i + radius + 1] = -1
    if peak - scores.max() < 0.05:
        return None
    return min(1.0, peak), x + i, y + j
