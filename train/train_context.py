"""Train the two-scale conflict verifier on candidate crops, excluding evaluation clips."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def network():
    layers = []
    channels = 48
    for c, stride in [(48, 2), (64, 1), (64, 2), (96, 1), (96, 2)]:
        layers.extend(
            [nn.Conv2d(channels, c, 3, stride, 1, bias=False), nn.BatchNorm2d(c), nn.SiLU()]
        )
        channels = c
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(96, 1)
    )


def load(cache):
    groups = [[], [], []]
    for name in ("train", "hard"):
        files = sorted((cache / name).glob("*.npz"))
        if len(files) != {"train": 194, "hard": 64}[name]:
            raise ValueError(f"Unexpected {name} cache size {len(files)}")
        print(name, len(files), flush=True)
        for path in files:
            with np.load(path) as f:
                data = f["data"]
                t, x, y, score, _, _ = f["stats"].T
                if name == "hard":
                    groups[2].append(data[score >= 0.25])
                    continue
                left, top, right, bottom = f["box"]
                lead = f["impact"] - t
                inside = (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
                groups[0].append(data[inside & (lead > 0) & (lead <= 1.1)])
                outside = (
                    (x < left - 0.08) | (x > right + 0.08) | (y < top - 0.08) | (y > bottom + 0.08)
                )
                groups[1].append(data[(outside | (lead > 2.5)) & (score >= 0.25)])
    return [np.concatenate(rows) for rows in groups]


def augment(batch, device):
    n = len(batch)
    x = torch.from_numpy(batch).to(device).float() / 32
    sign = (torch.rand(n, 1, device=device) > 0.5).float() * 2 - 1
    angle = (torch.rand(n, 1, device=device) - 0.5) * 0.8
    c, s = angle.cos(), angle.sin()
    rot = torch.stack((torch.cat((c * sign, s), 1), torch.cat((-s * sign, c), 1)), 1)
    # Output-to-input grid. Rotate vectors with the inverse transform.
    offset = (torch.rand(n, 2, 1, device=device) - 0.5) * 0.24
    scale = torch.rand(n, 1, 1, device=device) * 0.45 + 0.8
    grid = F.affine_grid(torch.cat([rot * scale, offset], 2), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False).reshape(n, 16, 3, 24, 24)
    uv = x[:, :, :2].permute(0, 1, 3, 4, 2).reshape(n, -1, 2) @ rot
    uv = uv.reshape(n, 16, 24, 24, 2).permute(0, 1, 4, 2, 3)
    gains = torch.rand(n, 1, 3, 1, 1, device=device) * 0.45 + 0.8
    return (torch.cat([uv, x[:, :, 2:]], 2) * gains).flatten(1, 2)


def fit(args):
    data = load(args.cache)
    print("patches", list(map(len, data)), flush=True)
    rng = np.random.default_rng(606)
    torch.manual_seed(606)
    model = network().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, total_steps=args.steps, pct_start=0.10
    )
    sizes = [32, 16, 16]
    y = torch.arange(64, device=args.device) < 32
    acc = 0
    for i in range(1, args.steps + 1):
        rows = np.concatenate([x[rng.integers(len(x), size=n)] for x, n in zip(data, sizes)])
        x = augment(rows, args.device)
        z = model(x).flatten()
        loss = F.binary_cross_entropy_with_logits(z, y.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        acc += loss.detach()
        if i % 100 == 0:
            print(i, float(acc) / 100, flush=True)
            acc = 0
        if i % 500 == 0 or i == args.steps:
            torch.save(model.state_dict(), args.out.with_suffix(f".{i}.pt"))
    model.eval().cpu()
    torch.onnx.export(
        model,
        torch.zeros(1, 48, 24, 24),
        args.out,
        dynamo=False,
        opset_version=17,
        input_names=["context"],
        output_names=["evidence"],
        dynamic_axes={"context": {0: "batch"}, "evidence": {0: "batch"}},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    fit(parser.parse_args())
