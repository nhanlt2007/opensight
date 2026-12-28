"""Causal motion history for fixed CCTV, independent of ground-plane fits."""

from collections import deque

import numpy as np

LAGS = 8
SIZE = (128, 72)


class MotionHistory:
    """Sample at up to 10 Hz. Each slice ends at the current presentation timestamp."""

    def __init__(self, scale=1):
        self.size = tuple(d * scale for d in SIZE)
        import cv2

        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.prev = None
        self.due = self.last = None
        self.history = deque(maxlen=LAGS)

    def update(self, image, ts):
        import cv2

        if self.last is None or ts < self.last or ts - self.last > 0.35:
            self.history.clear()
            self.prev = None
            self.due = ts
        if ts + 1e-6 < self.due:
            return None
        self.due = max(self.due + 0.1, ts + 0.05)
        gray = cv2.cvtColor(
            cv2.resize(image, (2 * self.size[0], 2 * self.size[1])), cv2.COLOR_BGR2GRAY
        )
        prev, last = self.prev, self.last
        self.prev, self.last = gray, ts
        if prev is None:
            return None
        diff = cv2.absdiff(gray, prev)
        if cv2.mean(diff)[0] > 42:
            self.history.clear()
            return None
        flow = self.flow.calc(prev, gray, None)
        flow = cv2.resize(flow, self.size) * (0.1 / max(0.04, ts - last))
        # Remove robust global translation, including slight camera vibration.
        flow -= np.median(flow[::4, ::4], axis=(0, 1))
        edge = cv2.resize(diff, self.size).astype(np.float32)
        channels = np.dstack((np.arcsinh(flow) * 0.5, np.log1p(edge / 8)))
        self.history.append(channels.transpose(2, 0, 1))
        if len(self.history) == LAGS:
            return np.concatenate(self.history)


# Raw logit thresholds. The heatmap is trained with class weighting, not calibrated
# as a crash probability. A lower threshold trades alert burden for recall.
LEVELS = {"guarded": 3.25, "balanced": 2.25, "review": 0.5}


def peaks(logits):
    """Subcell centroid around distinct local maxima, strongest first."""
    import cv2

    if not np.isfinite(logits).all():
        return []
    rows, cols = logits.shape
    maxima = cv2.dilate(logits, np.ones((5, 5), np.uint8))
    heat = np.where(logits == maxima, logits, -np.inf)
    found = []
    for _ in range(3):
        y, x = map(int, np.unravel_index(np.argmax(heat), heat.shape))
        value = float(heat[y, x])
        if value < -1:
            break
        i, j = max(0, y - 1), max(0, x - 1)
        mass = np.exp(logits[i : y + 2, j : x + 2] - value)
        yy, xx = np.indices(mass.shape)
        u = (j + 0.5 + float((xx * mass).sum() / mass.sum())) / cols
        v = (i + 0.5 + float((yy * mass).sum() / mass.sum())) / rows
        found.append({"point": (u, v), "logit": value})
        heat[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3] = -np.inf
    return found


class ConflictNet:
    def __init__(self):
        from pathlib import Path

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(
            str(Path(__file__).with_name("conflict.onnx")), opts, providers=["CPUExecutionProvider"]
        )
        self.history = MotionHistory()
        self.zoom = MotionHistory(2)
        self.previous = []

    def predict(self, state):
        mirror = state[:, :, ::-1].copy()
        mirror[::3] *= -1
        normal = self.net.run(None, {"motion": state[None]})[0][0, 0]
        flip = self.net.run(None, {"motion": mirror[None]})[0][0, 0, :, ::-1]
        return (normal + flip) * 0.5

    def step(self, image, ts):
        from math import dist

        import cv2

        state = self.history.update(image, ts)
        zoom = self.zoom.update(image, ts)
        if state is None or zoom is None:
            if not self.history.history or not self.zoom.history:
                self.previous = []
            return []
        small = cv2.resize(self.predict(state), (64, 36), interpolation=cv2.INTER_CUBIC)
        large = self.predict(zoom)
        candidates = peaks(np.maximum(small, large))
        for p in candidates:
            u, v = p["point"]
            i, j = int(v * 36), int(u * 64)
            other = min(float(small[i, j]), float(large[i, j]))
            prev = max(
                (r["logit"] for r in self.previous if dist(r["point"], p["point"]) < 0.08),
                default=0.0,
            )
            p["score"] = 0.63 * p["logit"] + 0.25 * max(0.0, prev) + 0.12 * other
        self.previous = candidates
        return candidates


def fuse(candidates, contacts, policy):
    """Only attach metric IDs and TTC when the same location has geometric support."""
    from math import dist

    from .alerts import COLLISION

    events = []
    for peak in candidates:
        nearest = min(contacts, key=lambda a: dist(a["point"], peak["point"]), default=None)
        support = nearest and dist(nearest["point"], peak["point"]) <= 0.08
        evidence = peak["score"] + (0.5 if support else 0.0)
        if evidence < LEVELS[policy]:
            continue
        event = {
            "kind": COLLISION,
            "ids": (),
            "horizon_s": 1.1,
            "source": "motion",
            "evidence": evidence,
            **peak,
        }
        if support:
            event.update(ids=nearest["ids"], ttc=nearest["ttc"], source="motion+metric")
        events.append(event)
    return sorted(events, key=lambda e: -e["evidence"])
