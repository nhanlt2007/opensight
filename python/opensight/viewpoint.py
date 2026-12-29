"""Estimate how closely the view resembles the fixed cameras used in training."""

import numpy as np


def layout(image):
    """Coarse color, edges and contrast without metadata or absolute resolution."""
    import cv2

    small = cv2.resize(image, (128, 72))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def pool(a):
        return cv2.resize(a, (8, 6), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()

    contrast = abs(gray.astype(np.float32) - cv2.GaussianBlur(gray, (5, 5), 0))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    edges = [np.abs(cv2.Sobel(gray, cv2.CV_32F, x, 1 - x)) for x in [0, 1]]
    return np.concatenate([pool(channel) for channel in [gray, hsv[:, :, 1], contrast, *edges]])


class Viewpoint:
    """Cache the score for a fixed view and refresh after cuts or drift."""

    def __init__(self):
        import json
        from pathlib import Path

        self.model = json.loads(Path(__file__).with_suffix(".json").read_text())
        self.last = None
        self.score = None

    def update(self, image, ts, reset=False):
        from .participants import rank

        if reset or self.last is None or not 0 <= ts - self.last < 2.0:
            score = rank(self.model, layout(image))
            self.score = (
                score if reset or self.last is None or ts < self.last else (score + self.score) / 2
            )
            self.last = ts
        return self.score


def adjustment(score, shift):
    """Increase the support required for a street-like or unstable view."""
    if score > 0.64:
        return min(4.8, 20 * (score - 0.64))
    if shift > 0.18:
        return 0
    return -min(1.05, 6 * (0.64 - score))
