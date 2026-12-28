"""Local, causal motion features for verification of a proposed collision."""

import numpy as np


def crop(history, u, v):
    import cv2

    _, h, w = history.shape
    i, j = round(u * w), round(v * h)
    # The two scales share a 48x48 field measured in their respective grids.
    x, y = i - 24, j - 24
    if x >= 0 and y >= 0 and i + 24 <= w and j + 24 <= h:
        part = history[:, y : y + 48, x : x + 48]
    else:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, i + 24), min(h, j + 24)
        part = np.zeros((24, 48, 48), dtype=np.float32)
        part[:, y0 - y : y1 - y, x0 - x : x1 - x] = history[:, y0:y1, x0:x1]
    return cv2.resize(part.transpose(1, 2, 0), (24, 24), interpolation=cv2.INTER_AREA).transpose(
        2, 0, 1
    )


def patch(state, zoom, point):
    return np.concatenate([crop(a, *point) for a in (state, zoom)])


class ContextVerifier:
    """Verify local motion at existing peaks with two scales and a mirrored pass."""

    def __init__(self, braking=False, trial=False):
        self.road = braking and not trial
        self.braking = braking
        from pathlib import Path

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        graph = "road.onnx" if self.road else "braking.onnx" if braking else "context.onnx"
        self.net = ort.InferenceSession(
            str(Path(__file__).with_name(graph)),
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.history = []

    def update(self, peaks, state, zoom, ts):
        items = [p for p in peaks if p["logit"] >= 0]
        self.history = [row for row in self.history if 0 < ts - row[0] <= 0.4]
        if not items:
            return
        batch = np.stack([patch(state, zoom, p["point"]) for p in items])
        # Match the quantized motion cache used during training.
        batch = np.rint(np.clip(batch, -3.95, 3.95) * 32) / 32
        mirror = batch[:, :, :, ::-1].copy()
        mirror[:, ::3] *= -1
        both = np.concatenate((batch, mirror))
        scores = self.net.run(None, {"context": both})[0].reshape(2, -1).mean(0)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite motion context")
        fresh = []
        for p, score in zip(items, scores):
            x, y = p["point"]
            nearby = [
                q
                for t, u, v, q in self.history
                if 0.04 <= ts - t and (u - x) ** 2 + (v - y) ** 2 <= 0.085**2
            ]
            prev = sorted(nearby, reverse=True)[:2]
            if self.road:
                p["road_verification"] = True
            key = "braking_rank" if self.braking else "context"
            p[key] = float(score)
            p[key + "_prior"] = sum(prev) / len(prev) if prev else -4.0
            fresh.append((ts, x, y, float(score)))
        self.history.extend(fresh)


def confirmation(peak):
    """Rank converging flow, paired trajectories and persistent local evidence."""
    score = peak["score"]
    if score < 0.5 or peak["context"] <= 0:
        return 0.0
    local = peak["context"] + 0.5 * peak["context_prior"]
    flow = peak.get("convergence", 0.0)
    pair = peak.get("support", 0.0) if peak.get("pair") else 0.0
    return max(
        (flow + 0.65 * (local + score) + 2 * pair) / 7.5,
        (5 * pair + score + 0.4 * local) / 6.25,
        (score + 0.5 * local + 0.25 * peak["prior"] + 2 * pair + 0.5 * min(flow, 3.0)) / 7.5,
    )
