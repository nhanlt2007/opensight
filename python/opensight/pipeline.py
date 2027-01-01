"""Causal keyframes and sparse, bidirectionally checked optical flow."""

import numpy as np

from .realtime import MODEL_ID
from .vision import Detection

PIPELINE_ID = MODEL_ID + "-lk5-v1"
GRID = np.array([(x, y) for x in (0.23, 0.5, 0.77) for y in (0.23, 0.5, 0.77)], dtype=np.float32)


class Keyframes:
    """Run one detector per five frames and measure motion between detections."""

    def __init__(self, detector, interval=5):
        if interval < 1:
            raise ValueError("invalid interval")
        self.detector = detector
        self.interval = interval
        self.previous = None
        self.count = 0
        self.keyframes = 0
        self.boxes = []
        self.recover_weak = False
        self.confirm_weak = False
        self.continue_weak = False
        self.sustained = False
        self.partial_tracks = False
        self.supported = []
        self._pending = []
        self.weak = []

    def __call__(self, bgr):
        import cv2

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.key = (
            self.count % self.interval == 0
            or self.previous is None
            or gray.shape != self.previous.shape
        )
        if self.key:
            from .participants import VEHICLES

            last_strong = self.boxes
            self.weak = []
            self.supported = []
            if (
                self.recover_weak
                and hasattr(self.detector, "_detect")
                and hasattr(self.detector, "threshold")
            ):
                cutoff = self.detector.threshold
                found = self.detector._detect(
                    bgr,
                    min(
                        0.02
                        if self.partial_tracks
                        else 0.03
                        if self.sustained
                        else 0.045
                        if self.continue_weak
                        else 0.06,
                        cutoff,
                    ),
                )
                self.boxes = [x for x in found if x.score > cutoff]
                self.weak = [x for x in found if x.score <= cutoff and x.label in VEHICLES][:16]
            else:
                self.boxes = self.detector(bgr)
            if self.confirm_weak:
                from .arc import corroborate

                prior = self._pending
                if self.continue_weak:
                    # Reconnect a high-confidence vehicle that becomes partially hidden.
                    # Require a fresh detector measurement even if LK succeeds.
                    prior = prior + [d for d in last_strong if d.label in VEHICLES]
                if prior and self.previous is not None and self.previous.shape == gray.shape:
                    prior = propagate(self.previous, gray, prior)
                else:
                    prior = []
                self._pending = self.weak
                self.supported, self.weak = corroborate(
                    self.weak,
                    prior,
                    self.boxes,
                    partial=self.continue_weak,
                    anchored=self.sustained,
                    partial_tracks=self.partial_tracks,
                )
                if self.sustained:
                    # A very weak measurement must match a confident prior.
                    # Never use it for a new identity or a second weak link.
                    self.weak = [d for d in self.weak if d.score >= 0.045]
                    self._pending = [
                        d for d in self._pending if d.score >= 0.045 or d in self.supported
                    ]
            self.keyframes += 1
        elif self.confirm_weak and self._pending:
            # Share the LK pyramids in sustained mode. Indices survive lost tracks.
            split = len(self.boxes) if self.sustained else 0
            batch = self.boxes[:split] + self._pending
            if self.boxes and not self.sustained:
                self.boxes = propagate(self.previous, gray, self.boxes)
            moved = propagate(self.previous, gray, batch, indexed=True)
            if self.sustained:
                self.boxes = [d for i, d in moved if i < split]
            approved = {id(d) for d in self.supported}
            rest = [(d, id(self._pending[i - split]) in approved) for i, d in moved if i >= split]
            self.supported = [d for d, ok in rest if ok]
            self.weak = [d for d, ok in rest if not ok]
            self._pending = [d for d, _ in rest]
        else:
            if self.boxes:
                self.boxes = propagate(self.previous, gray, self.boxes)
            if self.weak:
                self.weak = propagate(self.previous, gray, self.weak)
        self.count += 1
        self.previous = gray
        return self.boxes


def propagate(before, after, boxes, *, indexed=False, occluders=()):
    import cv2

    rect = np.array([d.xyxy for d in boxes], np.float32)
    wh = rect[:, 2:] - rect[:, :2]
    points = rect[:, None, :2] + wh[:, None, :] * GRID
    p = points.reshape(-1, 1, 2)
    opts = {
        "winSize": (15, 15),
        "maxLevel": 2,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 12, 0.03),
    }
    q, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, p, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(after, before, q, None, **opts)
    good = (
        ok.astype(bool) & valid.astype(bool) & (np.sum((back - p) ** 2, axis=2) < 2.25)
    ).reshape(len(boxes), -1)
    if occluders:
        # A foreground vehicle can supply excellent forward-backward matches
        # on the wrong surface. Only use points outside observed vehicles.
        for left, top, right, bottom in occluders:
            x, y = q.reshape(points.shape).transpose(2, 0, 1)
            good &= ~((left <= x) & (x <= right) & (top <= y) & (y <= bottom))
    delta = q.reshape(points.shape) - points
    h, w = after.shape
    moved = []
    for i, d in enumerate(boxes):
        if good[i].sum() < 3:
            continue
        motion = delta[i, good[i]]
        shift = np.median(motion, axis=0)
        if not np.isfinite(shift).all():
            continue
        # Estimate isotropic expansion around the centre, rejecting extreme jumps.
        offsets = points[i, good[i]] - (rect[i, :2] + wh[i] * 0.5)
        growth = np.clip(
            ((motion - shift) * offsets).sum() / max(float((offsets**2).sum()), 1.0), -0.08, 0.08
        )
        l, t, r, b = rect[i]
        x, y = map(float, shift)
        dw, dh = map(float, wh[i] * growth / 2)
        box = (
            max(0.0, float(l) + x - dw),
            max(0.0, float(t) + y - dh),
            min(w, float(r) + x + dw),
            min(h, float(b) + y + dh),
        )
        if box[2] - box[0] > 2 and box[3] - box[1] > 2:
            item = Detection(d.label, d.score, box)
            moved.append((i, item) if indexed else item)
    return moved


class PromptWorker:
    """At most one in-flight crop batch. Never attach stale answers across ID gaps."""

    def __init__(self, matcher, prompts, interval=25):
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(max_workers=1)
        self.matcher = matcher
        self.prompts = prompts
        self.interval = interval
        self.job = None
        self.cache = {}
        self.seen = set()
        self.completed = 0

    def labels(self, bgr, live, boxes, index, key):
        from PIL import Image

        self.seen.intersection_update(live)
        self.cache = {
            k: v for k, v in self.cache.items() if k in live and index - v[0] < self.interval
        }
        if self.job is not None and self.job.done():
            for k, item in zip(self.ids, self.job.result()):
                if k in self.seen and index - self.submitted < self.interval:
                    self.cache[k] = self.submitted, item
                    self.completed += 1
            self.job = None
        if key and self.job is None:
            self.ids = [k for k in live if k not in self.cache][:4]
            if self.ids:
                self.seen = set(self.ids)
                self.submitted = index
                image = Image.fromarray(bgr[:, :, ::-1])
                self.job = self.pool.submit(
                    self.matcher.match, image, [boxes[live[k]] for k in self.ids], self.prompts
                )
        labels = [None] * len(boxes)
        for k, (_, item) in self.cache.items():
            labels[live[k]] = item
        return labels

    def close(self):
        self.pool.shutdown(wait=True)
        if self.job is not None:
            self.job.result()


class Pipeline:
    """One causal step per image. Rust predicts and associates on every step."""

    backend = "ONNX + LK5"

    def __init__(self, session, prompts=None, interval=25):
        from .realtime import CpuDetector

        self.session = session
        self.flow = Keyframes(CpuDetector())
        self.worker = None
        if prompts:
            from .vision import MobileMatcher

            self.worker = PromptWorker(MobileMatcher(), prompts, interval)
            self.backend = "LK5 + CLIP"

    def step(self, bgr):
        size = bgr.shape[1], bgr.shape[0]
        boxes = self.session.plane.regions(self.flow(bgr), size)
        result = self.session.advance(boxes, size, online=True)
        labels = (
            self.worker.labels(bgr, result[1], boxes, self.flow.count - 1, self.flow.key)
            if self.worker
            else [None] * len(boxes)
        )
        return boxes, result, labels
