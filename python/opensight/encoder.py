"""Compact temporal encoder used in training and downstream appearance matching."""

import cv2
import numpy as np
import torch
from torch import nn

SIZE = 96


class TinyViT(nn.Module):
    def __init__(self, dim=192):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.pos = nn.Parameter(torch.randn(1, 36, dim) * 0.02)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    dim,
                    3,
                    3 * dim,
                    dropout=0.0,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(4)
            ],
            nn.LayerNorm(dim),
        )

    def forward(self, frame):
        x = self.patch(frame).flatten(2).transpose(1, 2)
        return self.blocks(x + self.pos)


class Appearance:
    def __init__(self, path, device="cpu"):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if weights["size"] != SIZE:
            raise ValueError("Unexpected patch encoder resolution")
        self.model = TinyViT()
        self.model.load_state_dict(weights["encoder"], strict=True)
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, rgb, regions):
        if not regions:
            return []
        crops = [cv2.resize(np.asarray(rgb.crop(d.xyxy)), (SIZE, SIZE)) for d in regions]
        batch = (
            torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(self.device).float() / 127.5
            - 1
        )
        # Preserve coarse layout with spatial pooling of the 6x6 patch lattice.
        x = self.model(batch).reshape(len(crops), 2, 3, 2, 3, -1).mean((2, 4)).flatten(1)
        return nn.functional.normalize(x, dim=1).cpu().tolist()
