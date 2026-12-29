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

    def __init__(self, threads=4, path=None):
        import onnxruntime as ort

        path = path or model_path()
        if not path.is_file():
            raise FileNotFoundError(
                "Prepare the model first with python -m opensight.realtime (add --world for YOLO-World)"
            )
        if threads < 1:
            raise ValueError("threads must be positive")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.name = self.net.get_inputs()[0].name
        self.height, self.width = self.net.get_inputs()[0].shape[-2:]
        self.labels = LABELS
        self.threshold = 0.25

    def __call__(self, frame):
        return self._detect(frame, self.threshold)

    def detail(self, frame):
        """Local crop only. Never lower the threshold of the full-frame model."""
        return self._detect(frame, max(0.08, 0.65 * self.threshold))

    def partial(self, frame):
        """Low-score local observations for the image tracker only."""
        return self._detect(frame, max(0.055, self.threshold * 0.35))

    def _detect(self, frame, threshold):
        import cv2

        h, w = frame.shape[:2]
        s = min(self.width / w, self.height / h)
        nw, nh = max(1, round(s * w)), max(1, round(s * h))
        x, y = (self.width - nw) // 2, (self.height - nh) // 2
        im = cv2.resize(frame, (nw, nh))
        if (nw, nh) != (self.width, self.height):
            im = cv2.copyMakeBorder(
                im,
                y,
                self.height - nh - y,
                x,
                self.width - nw - x,
                cv2.BORDER_CONSTANT,
                value=(114, 114, 114),
            )
        blob = cv2.dnn.blobFromImage(im, 1 / 255, swapRB=True)
        out = self.net.run(None, {self.name: blob})[0][0]
        return decode(out, w, h, nw, nh, x, y, self.labels, threshold)


def decode(out, w, h, nw, nh, x, y, classes=LABELS, threshold=0.25):
    import cv2

    candidates = out[:, out[4:].max(axis=0) >= threshold].T
    labels = candidates[:, 4:].argmax(axis=1)
    keep = np.isin(labels, list(classes))
    candidates, labels = candidates[keep], labels[keep]
    coords = candidates[:, :4].copy()
    coords[:, :2] -= coords[:, 2:] / 2
    scores = candidates[:, 4:].max(axis=1)
    results = []
    for i in cv2.dnn.NMSBoxes(coords.tolist(), scores.tolist(), threshold, 0.5):
        l, t, a, b = map(float, coords[i])
        box = (
            max(0.0, (l - x) * w / nw),
            max(0.0, (t - y) * h / nh),
            min(w, (l + a - x) * w / nw),
            min(h, (t + b - y) * h / nh),
        )
        if box[2] > box[0] and box[3] > box[1]:
            results.append(Detection(classes[labels[i]], float(scores[i]), box))
    return results


WORLD_LABELS = (
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "dog",
    "deer",
    "fallen cargo",
    "cardboard box",
    "traffic cone",
    "tire on road",
)
WORLD_HASH = "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792"
TEXT_HASH = "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31"
TEXT_URL = "https://huggingface.co/timm/vit_base_patch32_clip_224.openai/resolve/a6f597a30f7b82c51704746581f9a4e41421e878/open_clip_model.safetensors"


def world_path():
    return model_path().parent / "world-v2.onnx"


def prepare_world(prompts=WORLD_LABELS, local=None):
    """Compile the user's CLIP vocabulary into a static YOLO-World ONNX graph."""
    import json

    import onnx
    import open_clip
    import requests
    import torch
    from ultralytics import YOLOWorld

    prompts = [s.strip() for s in prompts]
    if not 1 <= len(prompts) <= 128 or len(set(prompts)) != len(prompts) or not all(prompts):
        raise ValueError("Supply 1..128 distinct nonempty prompts")
    target = world_path()
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp)
        for name, url, sha in [
            ("yolov8s-worldv2.pt", WEIGHTS.replace("yolo11n.pt", "yolov8s-worldv2.pt"), WORLD_HASH),
            ("open_clip_model.safetensors", TEXT_URL, TEXT_HASH),
        ]:
            src = Path(local) / name if local else target.parent / name
            if not src.is_file() and not local:
                with requests.get(url, stream=True, timeout=(15, 180)) as response:
                    response.raise_for_status()
                    with (folder / name).open("wb") as stream:
                        for chunk in response.iter_content(1 << 20):
                            stream.write(chunk)
                if _checksum(folder / name) != sha:
                    raise ValueError(name)
                os.replace(folder / name, src)
            if _checksum(src) != sha:
                raise ValueError("Unexpected model: " + name)
            if name.endswith(".pt"):
                (folder / name).write_bytes(src.read_bytes())
            else:
                text_path = src
        encoder = open_clip.create_model("ViT-B-32-quickgelu", pretrained=str(text_path)).eval()
        with torch.no_grad():
            embedding = encoder.encode_text(open_clip.tokenize(prompts), normalize=True)
        del encoder
        detector = YOLOWorld(str(folder / "yolov8s-worldv2.pt"))
        detector.model.txt_feats = embedding[None]
        detector.model.model[-1].nc = len(prompts)
        detector.model.names = dict(enumerate(prompts))
        result = detector.export(
            format="onnx", imgsz=[224, 384], simplify=False, opset=17, dynamic=False, device="cpu"
        )
        graph = onnx.load(result)
        entry = graph.metadata_props.add()
        entry.key = "opensight_prompts"
        entry.value = json.dumps(prompts)
        onnx.checker.check_model(graph)
        onnx.save(graph, result)
        os.replace(result, target)
    return target


def _checksum(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class WorldDetector(CpuDetector):
    backend = "YOLO-World"

    def __init__(self, threads=4):
        import json

        super().__init__(threads, world_path())
        names = json.loads(self.net.get_modelmeta().custom_metadata_map["opensight_prompts"])
        if self.net.get_outputs()[0].shape[1] != len(names) + 4:
            raise ValueError("YOLO-World vocabulary mismatch")
        self.labels = dict(enumerate(names))
        self.threshold = 0.16


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Export verified CPU models")
    p.add_argument("--weights", type=Path)
    p.add_argument("--world", action="store_true")
    p.add_argument("--prompt", action="append")
    p.add_argument("--local", type=Path)
    args = p.parse_args()
    if (args.prompt or args.local) and not args.world:
        p.error("--prompt and --local require --world")
    print(
        prepare_world(args.prompt or WORLD_LABELS, args.local)
        if args.world
        else prepare(args.weights)
    )
