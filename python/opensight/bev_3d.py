"""Monocular road-plane estimates. Metres are model predictions, not surveys."""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

REV = "fd2c22027eaf20374204f14099b8341e1925ad39"
MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
HASHES = {
    "config.json": "3417ccb9df6fafe7e03c46583db7185d15e8ad4f5bbbdd28295bb06cfb132b48",
    "model.safetensors": "ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124",
}


def cache():
    return Path(os.environ.get("OPENSIGHT_CACHE", Path.home() / ".cache" / "opensight"))


def prepare(local=None):
    import requests
    import torch
    from transformers import AutoModelForDepthEstimation

    cache().mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache()) as tmp:
        folder = Path(tmp)
        for name, sha in HASHES.items():
            if local:
                data = (Path(local) / name).read_bytes()
            else:
                response = requests.get(
                    f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}", timeout=(10, 120)
                )
                response.raise_for_status()
                data = response.content
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("Depth checkpoint mismatch")
            (folder / name).write_bytes(data)

        class Depth(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = AutoModelForDepthEstimation.from_pretrained(
                    folder, local_files_only=True, attn_implementation="eager", use_safetensors=True
                )

            def forward(self, x):
                return self.model(pixel_values=x).predicted_depth

        dest = cache() / "metric-outdoor-s.onnx"
        torch.onnx.export(
            Depth().eval(),
            torch.zeros(1, 3, 224, 392),
            folder / "depth.onnx",
            opset_version=17,
            dynamo=False,
            input_names=["image"],
            output_names=["depth"],
        )
        os.replace(folder / "depth.onnx", dest)
        return dest


class MetricDepth:
    def __init__(self, threads=4):
        import onnxruntime as ort

        path = cache() / "metric-outdoor-s.onnx"
        if not path.exists():
            raise FileNotFoundError("Run python -m opensight.bev_3d")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, bgr):
        import cv2

        x = cv2.resize(bgr, (392, 224))[:, :, ::-1].astype("f") / 255
        x -= np.array([0.485, 0.456, 0.406], dtype="f")
        x /= np.array([0.229, 0.224, 0.225], dtype="f")
        return self.net.run(None, {"image": x.transpose(2, 0, 1)[None]})[0][0]


@dataclass(frozen=True)
class Plane:
    coeff: np.ndarray
    aspect: float
    focal: float
    support: float

    @cached_property
    def height(self):
        return 1 / float(np.linalg.norm(self.coeff))

    def xyz(self, u, v):
        """Intersect a normalized pixel ray with n.X=1, in camera XYZ coordinates."""
        ray = np.array([(u - 0.5) / self.focal, (v - 0.5) / self.aspect / self.focal, 1.0])
        inverse = float(ray @ self.coeff)
        if not 1 / 75 < inverse < 1 / 0.5:
            return None
        return ray / inverse

    @cached_property
    def basis(self):
        normal = self.coeff * self.height
        right = np.cross(normal, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        forward = np.cross(right, normal)
        return right, forward

    def project(self, box, size):
        l, _, r, b = box
        if b >= 0.998 * size[1]:
            return None
        point = self.xyz((l + r) / 2 / size[0], b / size[1])
        if point is None:
            return None
        right, forward = self.basis
        return float(point @ right), float(point @ forward)


def fit_plane(depth, size, boxes=(), hfov=70.0):
    """Robust inverse-depth regression on unoccluded lower-image rays."""
    if not 25 <= hfov <= 135:
        raise ValueError("horizontal field of view out of range")
    # Broad support for elevated CCTV. If horizon or sky dominates the crop,
    # independently try a lower region weighted toward near-camera ground.
    return _fit(depth, size, boxes, hfov, True) or _fit(depth, size, boxes, hfov, False)


def _fit(depth, size, boxes, hfov, broad):
    h, w = depth.shape
    v, u = np.mgrid[int((0.25 if broad else 0.44) * h) : h : 4, 0:w:4]
    z = depth[v, u].astype(float)
    u, v = (u + 0.5) / w, (v + 0.5) / h
    valid = np.isfinite(z) & (z > 1) & (z < 75)
    for d in boxes:
        l, t, r, b = d.xyxy
        valid &= ~(
            (u >= l / size[0]) & (u <= r / size[0]) & (v >= t / size[1]) & (v <= b / size[1])
        )
    if valid.sum() < max(50, valid.size * 0.075):
        return None
    aspect = size[0] / size[1]
    f = 0.5 / np.tan(np.deg2rad(hfov / 2))
    A = np.column_stack(((u[valid] - 0.5) / f, (v[valid] - 0.5) / aspect / f, np.ones(valid.sum())))
    y = 1 / z[valid]
    if broad:
        A = A * z[valid, None]
        y = np.ones_like(y)
    weights = np.ones(len(y))
    for _ in range(6):
        coeff, _, rank, _ = np.linalg.lstsq(A * weights[:, None], y * weights, rcond=None)
        if rank < 3:
            return None
        residual = np.abs(A @ coeff - y)
        scale = max(0.001, 1.4826 * np.median(residual))
        weights = 1 / np.sqrt(1 + (residual / (1.5 * scale)) ** 2)
    inliers = np.abs(A @ coeff - y) < 0.16 * y
    if (
        inliers.mean() < 0.50
        or np.ptp(v[valid][inliers]) < 0.19
        or np.ptp(u[valid][inliers]) < 0.32
    ):
        return None
    if coeff[1] <= 0.01 or abs(coeff[0]) > 0.45 * coeff[1]:
        return None
    plane = Plane(coeff, aspect, f, float(inliers.mean()))
    return plane if 0.7 <= plane.height <= 24 else None


class AutoBEV:
    """Lock static-camera geometry, invalidate stale or discontinuous estimates."""

    def __init__(self, depth=None, interval=25, hfov=70.0, moving=False):
        self.depth = depth or MetricDepth()
        self.interval = interval
        self.retry_interval = 5
        self.hfov = hfov
        self.moving = moving
        self.plane = None
        self.index = 0
        self.generation = 0
        self.size = None

    def needs_depth(self, bgr):
        size = (bgr.shape[1], bgr.shape[0])
        missing = self.plane is None or self.size != size
        return self.index % self.interval == 0 or (
            missing and self.index % self.retry_interval == 0
        )

    def step(self, bgr, boxes, *, prediction=None):
        size = (bgr.shape[1], bgr.shape[0])
        if self.size != size:
            self.plane = None
            self.generation += 1
            self.size = size
        if self.needs_depth(bgr):
            depth = self.depth(bgr) if prediction is None else prediction
            new = fit_plane(depth, size, boxes, self.hfov)
            old = self.plane
            if old and new:
                jump = np.linalg.norm(new.coeff - old.coeff) / np.linalg.norm(old.coeff)
                if jump > 0.4:
                    self.generation += 1
                    self.plane = None
                elif self.moving:
                    self.plane = Plane(
                        0.85 * old.coeff + 0.15 * new.coeff, new.aspect, new.focal, new.support
                    )
            else:
                if old:
                    self.generation += 1
                self.plane = new
        self.index += 1
        return self.plane


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path)
    print(prepare(p.parse_args().local))
