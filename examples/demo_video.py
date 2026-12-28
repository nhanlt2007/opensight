"""Render a silent traffic comparison. With no input, use a controlled intersection."""

import argparse
from pathlib import Path

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np
from opensight import ConformalTracker

W, H = 640, 360
INK = (29, 21, 12)
WHITE = (248, 244, 232)
MINT = (197, 238, 74)
RED = (69, 66, 250)


def label(im, text, x, y, color=WHITE, scale=0.45, weight=1):
    cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, weight, cv2.LINE_AA)


def road():
    im = np.full((H, W, 3), (64, 83, 57), np.uint8)
    for x, y in [
        (60, 65),
        (90, 68),
        (180, 305),
        (505, 60),
        (555, 70),
        (596, 275),
        (420, 318),
        (36, 310),
    ]:
        for dx, dy, r, c in [
            (4, 7, 24, (41, 60, 42)),
            (0, 0, 23, (58, 98, 55)),
            (-5, -4, 16, (71, 114, 72)),
        ]:
            cv2.circle(im, (x + dx, y + dy), r, c, -1, cv2.LINE_AA)
    for r, color in [(65, (141, 148, 142)), (56, (82, 85, 84)), (52, (57, 54, 51))]:
        cv2.rectangle(im, (320 - r, 0), (320 + r, H), color, -1)
        cv2.rectangle(im, (0, 180 - r), (W, 180 + r), color, -1)
    for a, b in [(0, 255), (385, W)]:
        for x in range(a, b - 18, 34):
            cv2.line(im, (x, 180), (x + 17, 180), (92, 192, 216), 2)
    for a, b in [(0, 115), (245, H)]:
        for y in range(a, b - 16, 34):
            cv2.line(im, (320, y), (320, y + 16), (92, 192, 216), 2)
    for x in [245, 377]:
        for y in range(135, 229, 10):
            cv2.rectangle(im, (x, y), (x + 18, y + 4), (167, 167, 158), -1)
    for y in [105, 242]:
        for x in range(275, 368, 10):
            cv2.rectangle(im, (x, y), (x + 4, y + 13), (167, 167, 158), -1)
    return im


def car(im, x, y, angle, color):
    tile = np.zeros((42, 42, 3), np.uint8)
    for a, b, c in [
        ((2, 10), (39, 32), (32, 32, 30)),
        ((3, 11), (38, 30), color),
        ((9, 13), (30, 28), (63, 53, 44)),
        ((13, 14), (24, 27), color),
        ((36, 13), (38, 17), WHITE),
        ((36, 24), (38, 28), WHITE),
        ((3, 13), (5, 17), RED),
        ((3, 24), (5, 28), RED),
    ]:
        cv2.rectangle(tile, a, b, c, -1)
    tile = np.rot90(tile, angle)
    x, y = round(x), round(y)
    if 21 <= x < W - 21 and 21 <= y < H - 21:
        mask = tile[:, :, 0] > 0
        im[y - 21 : y + 21, x - 21 : x + 21][mask] = tile[mask]


def simulated():
    base = road()
    for i in range(94):
        t = i / 20
        im = base.copy()
        pts = [(65 + 62 * t, 205), (344, 322 - 26 * t), (590 - 33 * t, 156)]
        for (x, y), angle, color in zip(
            pts, [0, 1, 2], [(231, 161, 39), (60, 163, 240), (184, 194, 194)]
        ):
            car(im, x, y, angle, color)
        yield im, pts


def traffic(cap, queries, threshold, limit, min_width):
    if queries:
        from opensight.vision import OpenVocabulary
        from PIL import Image

        detector = OpenVocabulary()
    else:
        bg = cv2.createBackgroundSubtractorMOG2(history=180, varThreshold=32, detectShadows=True)
    i = 0
    while not limit or i < limit:
        ok, im = cap.read()
        if not ok:
            break
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        if queries:
            rgb = Image.fromarray(im[:, :, ::-1])
            pts = [
                d.center
                for d in detector.locate(rgb, queries, threshold)
                if d.xyxy[2] - d.xyxy[0] >= min_width
            ]
        else:
            mask = cv2.threshold(bg.apply(im), 220, 255, cv2.THRESH_BINARY)[1]
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pts = [
                (x + w / 2, y + h / 2)
                for x, y, w, h in map(cv2.boundingRect, contours)
                if 225 < w * h < 25000
            ]
        yield im, pts
        i += 1


def render(im, frame, i, fps, mode, calibrated, radius):
    side = (im.astype(float) * 0.62).astype(np.uint8)
    tracks = frame.tracks
    visible = {tr[0] for tr in tracks if tr[-1] == 0}
    hits = [
        r
        for r in frame.risks
        if r[2] <= 2 and i >= fps * 0.5 and r[0] in visible and r[1] in visible
    ]
    hot = {obj for pair in hits for obj in pair[:2]}
    for (tid, x, y, *_, missed), tube in zip(tracks, frame.tubes):
        color = RED if tid in hot else MINT
        if missed > 0:
            continue
        path = np.array([(x, y)] + [(u, v) for u, v, _ in tube])
        path = np.clip(path, -10000, 10000).round().astype(np.int32)
        layer = side.copy()
        for (cx, cy), (_, _, r) in zip(path[1:], tube):
            cv2.circle(
                layer,
                (cx, cy),
                min(2000, round(r)) if r is not None else radius,
                color,
                -1,
                cv2.LINE_AA,
            )
        cv2.addWeighted(layer, 0.25, side, 0.75, 0, side)
        cv2.polylines(side, [path], False, color, 2, cv2.LINE_AA)
        for pt in path[:: max(1, round(fps / 2))]:
            cv2.circle(side, pt, 4, color, -1, cv2.LINE_AA)
        cx, cy = path[0]
        cv2.circle(side, (cx, cy), 19, color, 2, cv2.LINE_AA)
        cv2.rectangle(side, (cx - 17, cy - 41), (cx + 17, cy - 23), INK, -1)
        label(side, f"{tid:02}", cx - 9, cy - 27, color)
    if hits:
        ttc = min(r[2] for r in hits)
        cv2.rectangle(side, (16, 16), (236, 54), RED, -1)
        label(side, f"2D TTC    {ttc:04.2f} s", 28, 42, WHITE, 0.66, 2)
    out = np.full((H + 100, W * 2, 3), INK, np.uint8)
    out[56 : 56 + H] = np.hstack([im, side])
    cv2.line(out, (W, 56), (W, 55 + H), INK, 3)
    label(out, "01   /   INPUT", 20, 35, WHITE, 0.61)
    label(out, mode, 465, 35, (175, 163, 149))
    label(out, "02   /   OPENSIGHT", W + 20, 35, MINT, 0.61)
    label(out, "2.5 s   FORECAST", 2 * W - 163, 35, WHITE)
    label(out, f"T + {i / fps:05.2f} s", 20, H + 84)
    label(out, "IMAGE PLANE     /     RESEARCH DEMO", 300, H + 84, (175, 163, 149))
    label(out, "95% TUBE" if calibrated else "DISC SWEEP", W + 20, H + 84, MINT)
    label(out, "2D OVERLAP IN 0-2 s", W + 218, H + 84, RED)
    label(out, f"{len(tracks):02} TRACKS", W + 505, H + 84)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, default=Path("demo.mp4"))
    p.add_argument("--query", action="append")
    p.add_argument("--threshold", type=float, default=0.15)
    p.add_argument(
        "--min-width", type=int, default=0, help="Minimum query box width after resizing"
    )
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--calibration", type=Path, help="N x H .npy calibration errors in 640x360 pixels"
    )
    args = p.parse_args()
    if args.input and args.output.resolve() == args.input.resolve():
        p.error("Choose an output different from the input")
    if args.output.suffix.lower() != ".mp4" or args.limit < 0:
        p.error("Expected MP4 output and a nonnegative frame limit")
    cap = cv2.VideoCapture(str(args.input)) if args.input else None
    fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else 20
    if not 1 <= fps <= 200:
        p.error("Unreadable video or invalid FPS")
    radius = 6 if args.input else 13
    tracker = ConformalTracker(
        dt=1 / fps, steps=round(fps * 2.5), radius=radius, gate=40, max_missing=3
    )
    if args.calibration:
        tracker.calibrate(np.load(args.calibration, allow_pickle=False).tolist())
    mode = ("OWL-ViT" if args.query else "MOTION") if args.input else "SIMULATION"
    stream = (
        traffic(cap, args.query, args.threshold, args.limit, args.min_width)
        if args.input
        else simulated()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = ffmpeg.write_frames(
        str(args.output),
        (2 * W, H + 100),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    count = 0
    try:
        writer.send(None)
        for i, (im, pts) in enumerate(stream):
            out = render(im, tracker.update(pts), i, fps, mode, bool(args.calibration), radius)
            writer.send(cv2.cvtColor(out, cv2.COLOR_BGR2RGB).tobytes())
            count += 1
    finally:
        writer.close()
        if cap is not None:
            cap.release()
    if not count:
        raise RuntimeError("No decoded frames")
    print(f"{args.output} | {count} frames | {fps:.2f} fps")


if __name__ == "__main__":
    main()
