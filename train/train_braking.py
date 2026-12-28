"""Train an occlusion-augmented verifier using retired development footage."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.real.cohort import cohorts
from benchmarks.real.context_data import manifest

from .road_data import groups as extra_groups
from .train_context import augment, network


def groups(crash, cache, roads):
    train, original, transfer = cohorts(crash)
    positive = {Path(a["path"]).stem: a["type"] for a in train[40:] + original + transfer}
    expected = {"train": {Path(a["path"]).stem for a in train[40:]}}
    for name in ("old", "normal", "hard"):
        expected[name] = {Path(a["name"]).stem for a in manifest() if a["group"] == name}
    if roads:
        with (crash / "metadata-real.csv").open() as f:
            positive.update({Path(a["path"]).stem: a["type"] for a in csv.DictReader(f)})
        expected.update(
            {k: {Path(r["name"]).stem for r in rows} for k, rows in extra_groups().items()}
        )
    parts = [[] for _ in range(7 if roads else 5)]
    for name, keys in expected.items():
        root = cache if name in ("train", "old", "normal", "hard") else roads
        paths = sorted((root / name).glob("*.npz"))
        if {p.stem for p in paths} != keys:
            raise ValueError(name)
        for p in paths:
            with np.load(p) as f:
                x = f["data"]
                t, u, v, s, _, _ = f["stats"].T
                if name in ("hard", "normal"):
                    parts[3 if name == "hard" else 4].append(x[s >= 0.3])
                    continue
                if name in ("control", "elevated", "additional"):
                    target = parts[5 if name == "control" else 6]
                    target.append(x[s >= 0.25])
                    target.append(x[s >= 1.75])
                    continue
                l, a, r, b = f["box"]
                dt = f["impact"] - t
                valid = (l <= u) & (u <= r) & (a <= v) & (v <= b) & (dt > 0) & (dt <= 1.3)
                parts[0].append(x[valid])
                if positive[p.stem] == "rear-end":
                    parts[1].append(x[valid])
                outside = (u < l - 0.08) | (u > r + 0.08) | (v < a - 0.08) | (v > b + 0.08)
                parts[2].append(x[(outside | (dt > 2.25)) & (s >= 0.25)])
    return [np.concatenate(a) for a in parts]


def fit(args):
    pool = groups(args.crash, args.cache, args.roads)
    sizes = [24, 8, 10, 4, 4, 6, 8] if args.roads else [24, 8, 18, 6, 8]
    print(
        "all positive, rear, background, hard, normal, optional control and highway",
        list(map(len, pool)),
        flush=True,
    )
    rng = np.random.default_rng(707)
    torch.manual_seed(707)
    model = network().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=args.steps, pct_start=0.1)
    y = (torch.arange(64, device=args.device) < 32).float()
    loss_sum = 0
    for i in range(1, args.steps + 1):
        x = np.concatenate(
            [a[rng.integers(len(a), size=n)] for a, n in zip(pool, sizes, strict=True)]
        )
        # Occlude a short temporal interval around the candidate in both scales.
        for j in rng.choice(64, 16, replace=False):
            t = rng.integers(1, 8)
            h, w = rng.integers(6, 19, 2)
            x[j].reshape(2, 8, 3, 24, 24)[:, t : t + 2, :, h - 4 : h + 4, w - 4 : w + 4] = 0
        z = model(augment(x, args.device)).flatten()
        loss = F.binary_cross_entropy_with_logits(z, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
        loss_sum += loss.detach()
        if i % 100 == 0:
            print(i, float(loss_sum) / 100, flush=True)
            loss_sum = 0
    model.eval().cpu()
    torch.save(model.state_dict(), args.out.with_suffix(".pt"))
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
    for key in ("crash", "cache", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--roads", type=Path)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--device", default="cpu")
    fit(parser.parse_args())
