"""One-to-one box matching for annotated recordings."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def match(regions, gt):
    if not regions or not gt:
        return {}
    rows = np.array([b.xyxy for b in regions])[:, None, :]
    cols = np.array(list(gt.values()))[None, :, :]
    area = np.maximum(
        np.minimum(rows[:, :, 2:], cols[:, :, 2:]) - np.maximum(rows[:, :, :2], cols[:, :, :2]), 0
    ).prod(-1)
    iou = area / np.maximum(
        (rows[:, :, 2:] - rows[:, :, :2]).prod(-1)
        + (cols[:, :, 2:] - cols[:, :, :2]).prod(-1)
        - area,
        1e-9,
    )
    a, b = linear_sum_assignment(np.where(iou >= 0.5, -1 - iou, 0))
    keys = list(gt)
    return {i: keys[j] for i, j in zip(a, b) if iou[i, j] >= 0.5}
