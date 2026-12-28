"""Retrieve verified 200-frame slices of two real UA-DETRAC recordings."""

import hashlib
import os
import struct
import tempfile
import zlib
from pathlib import Path

URL = "https://huggingface.co/datasets/abhineet123/ua_detrac/resolve/72045f434a646e6dc9b04e251a4108705cdfa5bf/ua_detrac_training_set.zip"
START, END = 2375185971, 2389486589
SHA = "db15d6f684792403ff318611f1fe2da78dde5081108fb83499002e63af16c256"


def sample_video(dense=False):
    start, end, digest, name, first = START, END, SHA, "MVI_40191", 1
    if dense:
        start, end = 4044098239, 4058757540
        digest = "7e9d42822e32dd579eeb692a13988c1a040bef09743c6af3a3b215402641aaa5"
        name, first = "MVI_40871", 607
    import cv2
    import numpy as np
    import requests

    directory = Path(os.environ.get("OPENSIGHT_CACHE", Path.home() / ".cache" / "opensight"))
    directory.mkdir(parents=True, exist_ok=True)
    chunk = directory / (name + ".part")
    if chunk.exists() and chunk.stat().st_size == end - start:
        data = chunk.read_bytes()
    else:
        data = b""
    if hashlib.sha256(data).hexdigest() != digest:
        with requests.get(
            URL, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=(10, 90), stream=True
        ) as resp:
            resp.raise_for_status()
            if resp.status_code != 206:
                raise OSError(
                    "Expected a byte range. Supply a local MP4 if this host blocks ranges."
                )
            data = resp.raw.read(end - start)
        if hashlib.sha256(data).hexdigest() != digest:
            raise OSError("Sample checksum mismatch")
        chunk.write_bytes(data)
    # Parse only the verified range, never extract archive paths.
    video = directory / (name + ".mp4")
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".mp4", delete=False) as f:
        tmp = Path(f.name)
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 540))
    try:
        if not writer.isOpened():
            raise OSError("OpenCV lacks an MP4 encoder")
        pos = 0
        for i in range(first, first + 200):
            sig, _, _, method, _, _, crc, packed, _, n, m = struct.unpack_from(
                "<4s5H3I2H", data, pos
            )
            entry = data[pos + 30 : pos + 30 + n]
            if (
                sig != b"PK\x03\x04"
                or method != 8
                or not entry.endswith(f"image{i:06}.jpg".encode())
            ):
                raise OSError("Unexpected archive layout")
            pos += 30 + n + m
            jpg = zlib.decompress(data[pos : pos + packed], -15)
            pos += packed
            if zlib.crc32(jpg) != crc:
                raise OSError("Invalid JPEG checksum")
            writer.write(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))
        writer.release()
        tmp.replace(video)
    finally:
        writer.release()
        tmp.unlink(missing_ok=True)
    return video
