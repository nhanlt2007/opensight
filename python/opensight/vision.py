"""Optional, independently pretrained open-vocabulary localizer."""

import warnings
from dataclasses import dataclass

MODEL = "google/owlvit-base-patch32"
REVISION = "cbc355fb364588351c5d51c7f74465e8e7ec6f72"


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    xyxy: tuple[float, float, float, float]

    @property
    def center(self):
        left, top, right, bottom = self.xyxy
        return ((left + right) / 2, (top + bottom) / 2)


class OpenVocabulary:
    """Load the pinned OWL-ViT weights only when requested."""

    def __init__(self, device="cpu", offline=False):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        options = {"revision": REVISION, "local_files_only": offline, "trust_remote_code": False}
        self.processor = AutoProcessor.from_pretrained(MODEL, **options)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                MODEL, use_safetensors=True, **options
            )
            .to(device)
            .eval()
        )
        self.device = device

    def locate(self, image, prompts, threshold=0.12):
        """Return class-agnostic NMS detections for a PIL RGB image."""
        import torch
        from torchvision.ops import box_convert, clip_boxes_to_image, nms

        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts or not all(isinstance(x, str) and x.strip() for x in prompts):
            raise ValueError("Supply one or more non-empty queries")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between zero and one")
        inputs = self.processor(
            text=[list(prompts)], images=image.convert("RGB"), return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            output = self.model(**inputs)
            scores, labels = output.logits[0].sigmoid().max(-1)
            boxes = box_convert(output.pred_boxes[0], "cxcywh", "xyxy")
            w, h = image.size
            boxes = clip_boxes_to_image(boxes * boxes.new_tensor([w, h, w, h]), (h, w))
            keep = (scores >= threshold) & (boxes[:, 2:] > boxes[:, :2]).all(-1)
            boxes, labels, scores = boxes[keep].cpu(), labels[keep].cpu(), scores[keep].cpu()
            return [
                Detection(prompts[int(labels[i])], float(scores[i]), tuple(boxes[i].tolist()))
                for i in nms(boxes, scores, 0.45)
            ]


class Proposals:
    """Torchvision MobileNetV3 + Faster R-CNN proposals, in the input image coordinates."""

    def __init__(self, device="cpu"):
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_fpn,
        )

        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        self.model = (
            fasterrcnn_mobilenet_v3_large_fpn(weights=weights, min_size=540, max_size=960)
            .to(device)
            .eval()
        )
        self.categories = weights.meta["categories"]
        self.device = device

    def __call__(self, image, threshold=0.35):
        import torch
        from torchvision.ops import nms
        from torchvision.transforms.functional import to_tensor

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid confidence threshold")
        with torch.inference_mode():
            out = self.model([to_tensor(image.convert("RGB")).to(self.device)])[0]
            boxes, scores, labels = (out[k].cpu() for k in ("boxes", "scores", "labels"))
            keep = nms(boxes, scores, 0.45)
            return [
                Detection(
                    self.categories[int(labels[i])], float(scores[i]), tuple(boxes[i].tolist())
                )
                for i in keep
                if scores[i] >= threshold and (boxes[i, 2:] - boxes[i, :2]).min() >= 8
            ]


class MobileMatcher:
    """OpenCLIP's timm FastViT visual tower and Apple's learned text tower."""

    revision = "59d35241939f6942255489b83c9068e48ebf57f8"

    def __init__(self, device="cpu", offline=False):
        import open_clip
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            "apple/MobileCLIP-S1-OpenCLIP",
            "open_clip_model.safetensors",
            revision=self.revision,
            local_files_only=offline,
        )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "MobileCLIP-S1",
            pretrained=path,
            device=device,
            image_mean=(0.0, 0.0, 0.0),
            image_std=(1.0, 1.0, 1.0),
            image_interpolation="bilinear",
        )
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer("MobileCLIP-S1")
        self.device = device
        self.cache_key = None

    def match(self, image, regions, prompts):
        import torch

        if not regions:
            return []
        key = tuple(prompts)
        with torch.inference_mode():
            if key != self.cache_key:
                alternatives = [
                    p
                    for p in ("car", "truck", "bus", "person", "motorcycle", "bicycle")
                    if p not in key
                    and not (p == "person" and "pedestrian" in key)
                    and not (p == "motorcycle" and "motorbike" in key)
                ]
                texts = [f"a photo of a {p}" for p in (*key, *alternatives)] + [
                    "road surface and background"
                ]
                self.text = self.model.encode_text(
                    self.tokenize(texts).to(self.device), normalize=True
                )
                self.cache_key = key
            images = torch.stack([self.preprocess(image.crop(box.xyxy)) for box in regions])
            vectors = self.model.encode_image(images.to(self.device), normalize=True)
            values, indices = (vectors @ self.text.T).max(-1)
            return [
                Detection(key[i], s, r.xyxy) if i < len(key) and s >= 0.16 else None
                for i, s, r in zip(indices.tolist(), values.tolist(), regions)
            ]


class TrafficVision:
    """Text queries on learned regions. The fallback supports COCO categories only."""

    def __init__(self, device="cpu", backend="auto", offline=False):

        if backend not in ("auto", "mobileclip", "torchvision"):
            raise ValueError("unknown detector backend")
        self.proposals = Proposals(device)
        self.matcher = None
        if backend != "torchvision":
            try:
                self.matcher = MobileMatcher(device, offline)
            except Exception as exc:
                # Hub exceptions differ across client releases. Keep matching and
                # fallback explicit and never downgrade a forced MobileCLIP run.
                if backend != "auto":
                    raise
                warnings.warn(
                    f"MobileCLIP unavailable ({type(exc).__name__}). Using COCO labels only.",
                    RuntimeWarning,
                )
        self.backend = "MobileCLIP" if self.matcher else "COCO only"

    def classify(self, image, regions, prompts):
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
            raise ValueError("provide nonempty text prompts")
        if self.matcher:
            return self.matcher.match(image, regions, prompts)
        aliases = {"motorbike": "motorcycle", "pedestrian": "person"}
        wanted = {aliases.get(p.lower(), p.lower()): p for p in prompts}
        return [
            Detection(wanted[d.label], d.score, d.xyxy) if d.label in wanted else None
            for d in regions
        ]

    def locate(self, image, prompts, threshold=0.35):
        return [d for d in self.classify(image, self.proposals(image, threshold), prompts) if d]
