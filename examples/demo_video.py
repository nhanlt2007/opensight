"""Render a real camera feed, tracked boxes and a two-second uncertainty map."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np
from opensight.traffic import RoadPlane, TrafficSession, profile
from opensight.vision import TrafficVision
from PIL import Image

BG = (24, 17, 11)
TEXT = (245, 242, 225)
DIM = (181, 164, 138)
TEAL = (195, 228, 65)
AMBER = (77, 189, 255)
RED = (82, 73, 255)
BLUE = (252, 172, 102)
DEFAULT = ["car", "truck", "bus", "pedestrian", "motorbike", "obstacle"]


def text(im, value, x, y, color=TEXT, scale=0.48, thick=1):
    cv2.putText(
        im, value, (int(x), int(y)), cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA
    )


def base_map(plane):
    tile = np.full((450, 480, 3), BG, np.uint8)
    if plane.sample:
        # Approximate median and lane markings in the sample's road plane.
        for a, b in [(34, 223), (257, 446)]:
            cv2.rectangle(tile, (a, 0), (b, 449), (43, 33, 23), -1)
            for x in range(a + 47, b - 8, 47):
                for y in range(0, 450, 30):
                    cv2.line(tile, (x, y), (x, y + 13), (77, 68, 53), 1)
        cv2.rectangle(tile, (227, 0), (253, 449), (45, 55, 32), -1)
    for y in range(0, 450, 45):
        cv2.line(tile, (0, y), (479, y), (55, 42, 31), 1)
    if not plane.sample:
        for x in range(0, 480, 48):
            cv2.line(tile, (x, 0), (x, 449), (55, 42, 31), 1)
    return tile


def render(bgr, boxes, labels, plane, result, backend, index, source):
    frame, live, mature, hits = result
    board = np.full((590, 1280, 3), BG, np.uint8)
    view = board[74:524, :800]
    h, w = bgr.shape[:2]
    scale = min(800 / w, 450 / h)
    width, height = round(w * scale), round(h * scale)
    dx, dy = (800 - width) // 2, (450 - height) // 2
    view[dy : dy + height, dx : dx + width] = cv2.resize(
        bgr, (width, height), interpolation=cv2.INTER_AREA
    )
    mapview = base_map(plane)

    def project(x, y):
        if plane.sample:
            pt = (240 + x * 1.34, 450 - (y - 270) * 0.48)
        elif plane.camera:
            x0, y0, x1, y1 = plane.camera["bounds"]
            pt = ((x / 10 - x0) * 480 / (x1 - x0), 450 - (y / 10 - y0) * 450 / (y1 - y0))
        else:
            pt = (x * 0.5, y * 450 / 540)
        return tuple(max(-4000, min(4000, round(v))) for v in pt)

    hot = {k for a, b, _ in hits for k in (a, b)}
    close = {
        k for a, b, t in frame.overlaps if t < 1.5 and a in mature and b in mature for k in (a, b)
    }
    paths = []
    tags = []
    used = []
    by_id = {row[0]: (row, tube) for row, tube in zip(frame.tracks, frame.tubes)}
    layer = mapview.copy()
    for tid, j in live.items():
        row, tube = by_id[tid]
        x, y = row[1:3]
        color = RED if tid in hot else AMBER if tid in close else TEAL if tid in mature else BLUE
        l, t, r, b = boxes[j].xyxy
        l, t, r, b = (
            round(dx + scale * l),
            round(dy + scale * t),
            round(dx + scale * r),
            round(dy + scale * b),
        )
        cv2.rectangle(view, (l, t), (r, b), color, 1, cv2.LINE_AA)
        item = labels[j]
        name = item.label if item else boxes[j].label
        title = f"{tid:02} {name[:14]}" if r - l >= 31 else str(tid)
        tw = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 0.4, 1)[0][0]
        for level in (0, -19, 19, -38, 38, -57, 57):
            tx, ty = min(l, 790 - tw), max(17, min(448, t + level))
            if any(
                tx < right and tx + tw + 9 > left and ty > top and ty - 18 < bottom
                for left, top, right, bottom in used
            ):
                continue
            used.append((tx, ty - 18, tx + tw + 9, ty))
            tags.append((title, tx, ty, tw, color))
            break
        origin = project(x, y)
        path = [origin]
        if tid in mature:
            for u, v, radius in tube:
                pt = project(u, v)
                path.append(pt)
                if radius is not None:
                    rad = radius + plane.radius
                    a = project(u + rad, v)[0]
                    b = project(u, v + rad)[1]
                    axes = (min(960, abs(a - pt[0])), min(900, abs(b - pt[1])))
                    cv2.ellipse(layer, pt, axes, 0, 0, 360, color, -1, cv2.LINE_AA)
        paths.append((tid, color, origin, path))
    for title, tx, ty, tw, color in tags:
        cv2.rectangle(view, (tx, ty - 17), (tx + tw + 8, ty), color, -1)
        text(view, title, tx + 4, ty - 4, BG, 0.4)
    cv2.addWeighted(layer, 0.17, mapview, 0.83, 0, mapview)
    for tid, color, origin, path in paths:
        if len(path) > 1:
            cv2.polylines(mapview, [np.array(path, np.int32)], False, color, 2, cv2.LINE_AA)
            for pt in path[:: max(1, round(plane.fps / 2))]:
                cv2.circle(mapview, pt, 3, color, -1, cv2.LINE_AA)
        cv2.circle(mapview, origin, 6, BG, -1, cv2.LINE_AA)
        cv2.circle(mapview, origin, 4, color, -1, cv2.LINE_AA)
        text(mapview, str(tid), origin[0] + 7, origin[1] - 5, TEXT, 0.4)
    board[74:524, 800:] = mapview
    text(board, "OPENSIGHT", 22, 45, TEAL, 0.86, 2)
    text(board, "/   " + backend + "    +    Rust", 215, 43, DIM, 0.53)
    text(board, f"{index / plane.fps:06.2f} s    |    {len(live):02} visible", 570, 43)
    text(board, "ROAD PLANE" if plane.metric else "IMAGE PLANE", 822, 44, TEXT, 0.61)
    text(board, "+ 2.0 s", 1166, 44, TEAL, 0.55)
    text(
        board,
        "CAMERA   /   " + ("UA-DETRAC  MVI 40191" if plane.sample else "LOCAL VIDEO"),
        20,
        551,
    )
    text(board, "Boxes show detector labels when no prompt wins", 20, 574, DIM, 0.4)
    text(board, source, 462, 551, TEAL, 0.45)
    text(board, "Approximate scale" if plane.sample else "Research use only", 462, 574, DIM, 0.41)
    if hits:
        cv2.rectangle(
            board,
            (800, 524),
            (1279, 589),
            RED if int(index * 4 / plane.fps) % 2 == 0 else (50, 40, 110),
            -1,
        )
        a, b, ttc = min(hits, key=lambda x: x[2])
        text(board, "HIGH COLLISION RISK", 820, 552, TEXT, 0.64, 2)
        text(board, f"#{a}  /  #{b}      TTC {ttc:.2f} s   |   projected", 820, 576)
    else:
        text(
            board,
            "TUBE OVERLAP" if close else "MOTION FORECAST",
            820,
            552,
            AMBER if close else TEXT,
            0.54,
        )
        text(board, "Blue = acquiring    /    Amber = overlap within 1.5 s", 820, 575, DIM, 0.41)
    return board


def encode_gif(src, dst):
    # Two-pass palette within a short, bounded filter graph.
    graph = "trim=duration=6,fps=6,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    subprocess.run(
        [
            ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-filter_complex",
            graph,
            "-loop",
            "0",
            str(dst),
        ],
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, default=Path("output_demo.mp4"))
    p.add_argument("--gif", type=Path, default=Path("assets/demo_preview.gif"))
    p.add_argument("--backend", choices=["auto", "mobileclip", "torchvision"], default="auto")
    p.add_argument("--query", action="append")
    p.add_argument("--encoder", type=Path)
    p.add_argument("--camera", type=Path, help="four reference points and road bounds in metres")
    p.add_argument("--calibration", type=Path)
    p.add_argument(
        "--label-interval",
        type=int,
        default=12,
        help="Maximum frames before refreshing a text label",
    )
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--log", type=Path, help="optional per-frame JSONL diagnostics")
    args = p.parse_args()
    if args.output.suffix.lower() != ".mp4" or args.gif.suffix.lower() != ".gif" or args.limit < 0:
        p.error("Require an MP4 output, GIF preview and nonnegative limit")
    if args.label_interval < 1:
        p.error("label interval must be positive")
    if args.camera and not args.input:
        p.error("The sample already has camera geometry")
    targets = [args.output, args.gif] + ([args.log] if args.log else [])
    if len({x.resolve() for x in targets}) != len(targets) or any(
        x.resolve() == y.resolve()
        for x in targets
        for y in (args.input, args.encoder, args.calibration, args.camera)
        if y
    ):
        p.error("Input and output paths must be distinct")
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    from opensight.sample import sample_video

    sample = args.input is None
    src = sample_video() if sample else args.input
    if not src.is_file() or any(x.resolve() == src.resolve() for x in targets):
        p.error("Missing input video or conflicting output")
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not 1 <= fps <= 240:
        cap.release()
        p.error("Unreadable video or invalid FPS")
    cam = json.loads(args.camera.read_text()) if args.camera else None
    plane = RoadPlane(fps, sample, cam)
    encoder = None
    digest = None
    if args.encoder:
        from opensight.encoder import Appearance

        digest = hashlib.sha256(args.encoder.read_bytes()).hexdigest()
        encoder = Appearance(args.encoder)
    if sample and not args.encoder and not args.calibration:
        args.calibration = Path(__file__).resolve().parents[1] / "assets/mvi40191.json"
    errors = (
        profile(args.calibration, plane, "mobilenet-fpn-035", digest) if args.calibration else None
    )
    if args.calibration:
        origin = json.loads(args.calibration.read_text()).get("source", "")
        if origin.startswith("sha256:"):
            with src.open("rb") as stream:
                checksum = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(chunk)
            if "sha256:" + checksum.hexdigest() == origin:
                p.error("Use a held-out recording instead of the calibration video")
    session = TrafficSession(plane, errors)
    vision = TrafficVision(backend=args.backend)
    print(
        f"Detector: {vision.backend} | input {fps:.2f} Hz | horizon {plane.steps} | calibration paths {len(errors or [])}",
        flush=True,
    )
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
    label_cache = {}
    count = alert_frames = calibrated = 0
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        video = Path(tmp) / "render.mp4"
        writer = ffmpeg.write_frames(
            str(video),
            (1280, 590),
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        log = args.log.open("w", encoding="utf-8") if args.log else None
        try:
            writer.send(None)
            while not args.limit or count < args.limit:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                boxes = plane.regions(vision.proposals(rgb), rgb.size)
                features = encoder(rgb, boxes) if encoder else None
                active = session.q is not None
                result = session.advance(boxes, rgb.size, features, online=errors is None)
                frame, live, mature, hits = result
                # Detect every frame. Cache text only while the same ID is observed continuously.
                label_cache = {
                    k: v
                    for k, v in label_cache.items()
                    if k in live and count - v[0] < args.label_interval
                }
                refresh = [k for k in live if k not in label_cache]
                chosen = vision.classify(
                    rgb, [boxes[live[k]] for k in refresh], args.query or DEFAULT
                )
                for k, d in zip(refresh, chosen):
                    label_cache[k] = (count, d)
                labels = [None] * len(boxes)
                for k, j in live.items():
                    labels[j] = label_cache[k][1]

                tag = (
                    "Split conformal  /  alpha 0.05"
                    if errors
                    else (
                        "Proxy tubes  /  alpha 0.05"
                        if active
                        else f"Collecting tracks  {len(session.learned)}/39"
                    )
                )
                image = render(bgr, boxes, labels, plane, result, vision.backend, count, tag)
                writer.send(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes())
                if log:
                    print(
                        json.dumps(
                            {
                                "frame": count,
                                "tracks": live,
                                "mature": sorted(mature),
                                "alerts": hits,
                                "labels": [d.label if d else None for d in labels],
                                "xyxy": [d.xyxy for d in boxes],
                                "ttc": frame.risks,
                                "calibrated": active,
                                "overlaps": frame.overlaps,
                            }
                        ),
                        file=log,
                    )
                count += 1
                alert_frames += bool(hits)
                calibrated += int(active and bool(mature))
        finally:
            writer.close()
            cap.release()
            if log:
                log.close()
        if not count:
            raise RuntimeError("No frames decoded")
        probe = cv2.VideoCapture(str(video))
        decoded = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        probe.release()
        if decoded != count:
            raise RuntimeError(f"Encoded {decoded}/{count} frames")
        with tempfile.TemporaryDirectory(dir=args.gif.parent) as gifs:
            preview = Path(gifs) / "preview.gif"
            encode_gif(video, preview)
            with Image.open(preview) as gif:
                n = gif.n_frames
            os.replace(preview, args.gif)
        os.replace(video, args.output)
    print(f"{args.output} | {count} frames | {calibrated} with tubes | {alert_frames} alert frames")
    print(
        f"{args.gif} | {n} frames | {count / (time.perf_counter() - start):.2f} processed FPS including GIF, excluding model load"
    )


if __name__ == "__main__":
    main()
