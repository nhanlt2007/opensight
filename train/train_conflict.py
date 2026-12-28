"""Fit a small causal impact heatmap on the ACCIDENT train split only."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from opensight.conflict import LAGS, MotionHistory
from torch import nn
from torch.nn import functional as F

from benchmarks.real.cohort import cohorts


def network():
    layers = []
    channels = LAGS * 3
    for c, stride, dilation in [
        (32, 2, 1),
        (48, 1, 1),
        (64, 2, 1),
        (64, 1, 1),
        (64, 1, 2),
        (48, 1, 1),
        (32, 1, 1),
    ]:
        layers.extend(
            [
                nn.Conv2d(channels, c, 3, stride, dilation, dilation, bias=False),
                nn.BatchNorm2d(c),
                nn.SiLU(),
            ]
        )
        channels = c
    return nn.Sequential(*layers, nn.Conv2d(32, 1, 1))


def windows(rows, cache):
    data = []
    for row in rows:
        file = cache / (Path(row["path"]).stem + ".npz")
        with np.load(file) as f:
            times = f["times"]
            diff = f["impact"] - times
            features = f["features"]
        bounds = np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
        valid = [
            i
            for i in range(LAGS - 1, len(times))
            if times[i] - times[i - LAGS + 1] <= 1.05
            and np.diff(times[i - LAGS + 1 : i + 1]).max() <= 0.35
        ]
        pos = [i for i in valid if 0 < diff[i] <= 1.1]
        neg = [i for i in valid if diff[i] > 2.0]
        if pos:
            data.append((features, bounds, pos, neg))
    return data


def traffic(root):
    """Extra background windows from three non-evaluation sequences."""
    cv2.setNumThreads(1)
    records = []
    for seq in (12, 33, 35):
        folder = next(f for f in root.glob(f"detrac_{seq}_*") if f.is_dir())
        frames = sorted(folder.glob("image*.jpg"))
        history = MotionHistory()
        features = []
        for i, p in enumerate(frames):
            history.update(cv2.imread(str(p)), i / 25)
            if history.last == i / 25 and history.history:
                features.append(np.rint(history.history[-1].clip(-3.95, 3.95) * 32).astype(np.int8))
        records.append(np.stack(features))
    return records


def batch(data, n, rng, roads):
    x, y = [], []
    for _ in range(n):
        if roads and rng.random() < 0.15:
            feats = roads[rng.integers(len(roads))]
            i = rng.integers(LAGS, len(feats) + 1)
            x.append(feats[i - LAGS : i])
            y.append(np.zeros(4))
            continue
        feats, box, pos, neg = data[rng.integers(len(data))]
        negative = neg and rng.random() < 0.40
        i = rng.choice(neg if negative else pos)
        x.append(feats[i - LAGS + 1 : i + 1])
        y.append(np.zeros(4) if negative else box)
    return torch.from_numpy(np.stack(x)), torch.tensor(np.stack(y), dtype=torch.float32)


def augment(x, y, device):
    n = len(x)
    x = x.to(device).float().reshape(n, -1, 72, 128) / 32
    y = y.to(device)
    center = (y[:, :2] + y[:, 2:]) * 0.5
    scale = torch.rand(n, 1, device=device) * 1.05 + 0.40
    flip = (torch.rand(n, 1, device=device) > 0.5).float() * 2 - 1
    factors = torch.cat((flip, torch.ones_like(flip)), 1) * scale
    offset = torch.rand(n, 2, device=device) * 0.28 - 0.14
    angle = (torch.rand(n, 1, device=device) - 0.5) * 0.75
    c, s = angle.cos(), angle.sin()
    rot = torch.stack((torch.cat((c, s), 1), torch.cat((-s, c), 1)), 1)
    pos = (((center - 0.5) * factors)[:, None] @ rot).squeeze(1) + 0.5 + offset
    grid = mesh(72, 128, device)
    sample = (
        ((grid - 0.5 - offset[:, None, None]) @ rot.transpose(1, 2)[:, None])
        / factors[:, None, None]
        * 2
    )
    x = F.grid_sample(x, sample, align_corners=False)
    x = x.reshape(n, LAGS, 3, 72, 128)
    gains = torch.rand(n, 1, device=device) * 0.6 + 0.7
    mult = torch.cat((factors.sign() * scale.sqrt(), gains), 1)
    x = x * mult[:, None, :, None, None]
    uv = x[:, :, :2].permute(0, 1, 3, 4, 2).reshape(n, -1, 2) @ rot
    x = torch.cat((uv.reshape(n, LAGS, 72, 128, 2).permute(0, 1, 4, 2, 3), x[:, :, 2:]), 2).flatten(
        1, 2
    )
    spread = ((y[:, 2:] - y[:, :2]) * scale * 0.34).clamp(min=0.038, max=0.095)
    dist = ((mesh(18, 32, device) - pos[:, None, None]) / spread[:, None, None]).square().sum(-1)
    label = torch.exp(-0.5 * dist) * (y[:, 2] > 0).float()[:, None, None]
    return x, label


def mesh(h, w, device):
    v, u = torch.meshgrid(
        (torch.arange(h, device=device) + 0.5) / h,
        (torch.arange(w, device=device) + 0.5) / w,
        indexing="ij",
    )
    return torch.stack((u, v), -1)


def run(args):
    rng = np.random.default_rng(50)
    torch.manual_seed(50)
    rows = cohorts(args.root)[0]
    data = windows(rows[40:], args.cache)
    print("train", len(data), "development", len(rows[:40]), flush=True)
    roads = traffic(args.traffic) if args.traffic else []
    model = network().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, total_steps=args.steps, pct_start=0.10
    )
    loss_sum = 0
    for i in range(1, args.steps + 1):
        x, y = augment(*batch(data, 32, rng, roads), args.device)
        z = model(x)[:, 0]
        loss = (F.softplus(-z) * y * 12 + F.softplus(z) * (1 - y) ** 4).mean()
        peak = z.flatten(1).logsumexp(1) - 3
        loss = loss + 0.10 * F.binary_cross_entropy_with_logits(
            peak, y.flatten(1).amax(1).clamp(0, 1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        loss_sum += loss.detach()
        if i % 100 == 0:
            print(i, float(loss_sum) / 100, flush=True)
            loss_sum = 0
        if i % 500 == 0 or i == args.steps:
            torch.save(model.state_dict(), args.out.with_suffix(f".{i}.pt"))
    model.eval().cpu()
    torch.onnx.export(
        model,
        torch.zeros(1, 24, 72, 128),
        args.out,
        opset_version=17,
        dynamo=False,
        input_names=["motion"],
        output_names=["logits"],
        dynamic_axes={k: {2: k + "_height", 3: k + "_width"} for k in ("motion", "logits")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--traffic", type=Path)
    p.add_argument("--steps", type=int, default=2500)
    run(p.parse_args())
