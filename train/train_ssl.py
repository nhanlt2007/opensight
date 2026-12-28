"""Predict future patch embeddings from two earlier video frames."""

import argparse
import random
import time
from collections import deque
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
from opensight.encoder import SIZE, TinyViT
from torch import nn
from torch.nn import functional as F


class FutureEncoder(nn.Module):
    def __init__(self, dim=192):
        super().__init__()
        self.online = TinyViT(dim)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.TransformerEncoderLayer(dim, 3, dim * 2, dropout=0.0, batch_first=True),
            nn.Linear(dim, dim),
        )

    def forward(self, batch):
        past, now = self.online(torch.cat([batch[:, 0], batch[:, 1]])).chunk(2)
        forecast = self.predictor(torch.cat([now, now - past], dim=-1))
        with torch.no_grad():
            future = self.target(batch[:, 2])
        alignment = 1 - F.cosine_similarity(forecast.float(), future.float(), dim=-1).mean()
        spread = now.float().std(dim=0, unbiased=False)
        return (
            alignment
            + 0.2 * F.smooth_l1_loss(forecast.float(), future.float())
            + 0.1 * F.relu(0.5 - spread).mean()
        )

    @torch.no_grad()
    def advance(self):
        for source, target in zip(self.online.parameters(), self.target.parameters()):
            target.lerp_(source, 0.01)


def clips(paths, gap):
    """Loop over files sequentially with bounded shuffle and decode memory."""
    while True:
        random.shuffle(paths)
        found = False
        buf = []
        for path in paths:
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise ValueError(f"Cannot decode {path}")
            window = deque(maxlen=2 * gap + 1)
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    image = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                    window.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    if len(window) == window.maxlen:
                        found = True
                        buf.append(np.stack((window[0], window[gap], window[-1])))
                        if len(buf) == 128:
                            yield buf.pop(random.randrange(len(buf)))
            finally:
                cap.release()
        if not found:
            raise ValueError("No readable video has at least 2*gap+1 frames")
        random.shuffle(buf)
        yield from buf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("videos", nargs="*", type=Path)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--gap", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("runs/encoder.pt"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if min(args.steps, args.gap) < 1 or args.batch < 2 or not (args.smoke or args.videos):
        p.error("Supply video paths or --smoke, steps/gap >= 1 and batch >= 2")
    if args.smoke and not args.videos:
        from opensight.sample import sample_video

        args.videos = [sample_video()]
    paths = set()
    for source in args.videos:
        if source.is_dir():
            paths.update(
                p.resolve() for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".mp4"
            )
        elif source.is_file():
            paths.add(source.resolve())
        else:
            p.error(f"Missing video {source}")
    if not paths or args.out.resolve() in paths:
        p.error("Provide readable traffic videos and a separate checkpoint path")
    args.videos = sorted(paths)
    if args.smoke:
        args.batch = 4
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = FutureEncoder().to(device)
    opt = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    data = clips(args.videos, args.gap)
    steps = 3 if args.smoke else args.steps
    start = time.monotonic()
    try:
        for step in range(1, steps + 1):
            rgb = np.stack([next(data) for _ in range(args.batch)])
            batch = torch.from_numpy(rgb).permute(0, 1, 4, 2, 3).to(device).float() / 255
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = model(batch * 2 - 1)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            model.advance()
            if step == 1 or step % 100 == 0 or step == steps:
                print(
                    f"{device} step {step}/{steps} loss={loss.item():.5f} elapsed={time.monotonic() - start:.2f}s"
                )
    finally:
        data.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder": model.target.state_dict(),
            "online": model.online.state_dict(),
            "predictor": model.predictor.state_dict(),
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "architecture": "opensight-tinyvit-96-v1",
            "gap": args.gap,
            "size": SIZE,
            "steps": steps,
            "seed": args.seed,
        },
        args.out,
    )


if __name__ == "__main__":
    main()
