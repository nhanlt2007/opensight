"""Optional fixed-size ONNX Runtime detector. No Torch dependency during replay."""

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

from .vision import Detection

MODEL_ID = "yolo11n-512x288-coco025-v1"
WEIGHTS = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
DIGEST = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
LABELS = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def model_path():
    return Path(os.environ.get("OPENSIGHT_CACHE", Path.home() / ".cache" / "opensight")) / (
        MODEL_ID + ".onnx"
    )


def prepare(weights=None):
    """Verify the exact upstream checkpoint before deserializing it."""
    import requests

    target = model_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "yolo11n.pt"
        if weights:
            data = Path(weights).read_bytes()
        else:
            with requests.get(WEIGHTS, timeout=(10, 90)) as response:
                response.raise_for_status()
                data = response.content
        if hashlib.sha256(data).hexdigest() != DIGEST:
            raise ValueError("Unexpected YOLO11n checkpoint")
        path.write_bytes(data)
        from ultralytics import YOLO

        exported = YOLO(str(path)).export(
            format="onnx", imgsz=[288, 512], opset=17, simplify=False, device="cpu", dynamic=False
        )
        os.replace(exported, target)
    return target


class CpuDetector:
    backend = "YOLO11n CPU"

    def __init__(self, threads=4):
        import onnxruntime as ort

        if not model_path().is_file():
            raise FileNotFoundError("Prepare the model first with python -m opensight.realtime")
        if threads < 1:
            raise ValueError("threads must be positive")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(model_path()), opts, providers=["CPUExecutionProvider"])
        self.name = self.net.get_inputs()[0].name

    def __call__(self, frame):
        import cv2

        h, w = frame.shape[:2]
        s = min(512 / w, 288 / h)
        nw, nh = max(1, round(s * w)), max(1, round(s * h))
        x, y = (512 - nw) // 2, (288 - nh) // 2
        im = cv2.resize(frame, (nw, nh))
        if (nw, nh) != (512, 288):
            im = cv2.copyMakeBorder(
                im, y, 288 - nh - y, x, 512 - nw - x, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )
        blob = cv2.dnn.blobFromImage(im, 1 / 255, swapRB=True)
        out = self.net.run(None, {self.name: blob})[0][0]
        return decode(out, w, h, nw, nh, x, y)


def decode(out, w, h, nw, nh, x, y):
    import cv2

    candidates = out[:, out[4:].max(axis=0) >= 0.25].T
    labels = candidates[:, 4:].argmax(axis=1)
    keep = np.isin(labels, list(LABELS))
    candidates, labels = candidates[keep], labels[keep]
    coords = candidates[:, :4].copy()
    coords[:, :2] -= coords[:, 2:] / 2
    scores = candidates[:, 4:].max(axis=1)
    results = []
    for i in cv2.dnn.NMSBoxes(coords.tolist(), scores.tolist(), 0.25, 0.5):
        l, t, a, b = map(float, coords[i])
        box = (
            max(0.0, (l - x) * w / nw),
            max(0.0, (t - y) * h / nh),
            min(w, (l + a - x) * w / nw),
            min(h, (t + b - y) * h / nh),
        )
        if box[2] > box[0] and box[3] > box[1]:
            results.append(Detection(LABELS[labels[i]], float(scores[i]), box))
    return results


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Export a pinned Ultralytics YOLO11n model for CPU inference"
    )
    p.add_argument("--weights", type=Path)
    print(prepare(p.parse_args().weights))
