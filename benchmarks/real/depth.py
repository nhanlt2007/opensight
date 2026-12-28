"""KITTI official depth selection: sorted validation RGB files, stride 100."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from opensight.bev_3d import MetricDepth, fit_plane


def evaluate(pairs):
    model = MetricDepth()
    errors = []
    relative = []
    fits = 0
    for rgb, gt in pairs:
        image = cv2.imread(str(rgb))
        actual = cv2.imread(str(gt), cv2.IMREAD_UNCHANGED) / 256.0
        y = model(image)
        plane = fit_plane(y, image.shape[1::-1])
        fits += int(plane is not None)
        pred = cv2.resize(y, image.shape[1::-1])
        mask = (actual >= 1) & (actual <= 75)
        diff = np.abs(pred[mask] - actual[mask])
        errors.extend(diff)
        relative.extend(diff / actual[mask])
    print(
        f"images={len(pairs)} pixels={len(errors)} depth MAE={np.mean(errors):.3f} m AbsRel={np.mean(relative):.4f} plane accepted={fits}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    folder = p.parse_args().root
    images = sorted((folder / "image").glob("*.png"))[::100]
    if len(images) != 10:
        raise ValueError("Expected KITTI val_selection_cropped")
    evaluate(
        [
            (
                im,
                folder
                / "groundtruth_depth"
                / im.name.replace("_image_000", "_groundtruth_depth_000"),
            )
            for im in images
        ]
    )
