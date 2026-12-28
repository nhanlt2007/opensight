"""Optional, independently pretrained open-vocabulary localizer."""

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
