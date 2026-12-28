"""Fetch only the labeled normal clips of a pinned Roundabout-TAU archive."""

import argparse
import io
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/yl4300/Roundabout-TAU/resolve/489ae6e697cc7423b9c7fc53348e6bb4ae693536/"
LENGTH = 7117574683


class Ranges(io.RawIOBase):
    """Minimal buffered HTTPS reader for the central directory and selected members."""

    def __init__(self):
        self.pos = self.start = 0
        self.block = b""

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=os.SEEK_SET):
        self.pos = (0, self.pos, LENGTH)[whence] + offset
        if self.pos < 0:
            raise OSError("Invalid offset")
        return self.pos

    def read(self, n=-1):
        end = min(self.pos + n, LENGTH) if n >= 0 else LENGTH
        if end <= self.pos:
            return b""
        if not (self.start <= self.pos and end <= self.start + len(self.block)):
            start = max(0, self.pos - 131072) if self.pos > LENGTH - 131072 else self.pos
            stop = min(LENGTH, max(end, start + 131072))
            if stop - start > 256 * 1024**2:
                raise ValueError("Excessive range")
            for i in range(4):
                try:
                    with requests.get(
                        BASE + "videos.zip",
                        headers={"Range": f"bytes={start}-{stop - 1}"},
                        stream=True,
                        timeout=(20, 120),
                    ) as resp:
                        resp.raise_for_status()
                        if (
                            resp.status_code != 206
                            or resp.headers.get("Content-Range")
                            != f"bytes {start}-{stop - 1}/{LENGTH}"
                        ):
                            raise ValueError("Mismatched reply")
                        block = resp.content
                        if len(block) != stop - start:
                            raise OSError("Incomplete response")
                        self.start, self.block = start, block
                        break
                except (requests.RequestException, OSError):
                    if i == 3:
                        raise
                    time.sleep(2**i)
        result = self.block[self.pos - self.start : end - self.start]
        self.pos = end
        return result


def normals(root):
    labels = json.loads((root / "categories.json").read_text())
    names = [Path(r["video"]).name for r in labels if r["conversations"][-1]["value"] == "A"]
    if len(set(names)) != 66 or len(names) != 66 or any(not n.endswith(".mp4") for n in names):
        raise ValueError("Unexpected labels")
    return sorted(names)


def download(root):
    root.mkdir(parents=True, exist_ok=True)
    r = requests.get(BASE + "annotations/roundabout_vau_category_qa_pairs.json", timeout=30)
    r.raise_for_status()
    (root / "categories.json").write_bytes(r.content)
    download_members(root, normals(root))


def download_members(root, names):
    tail = Ranges()
    tail.seek(LENGTH - 131072)
    tail.read()
    with zipfile.ZipFile(tail) as z:
        entries = {Path(f.filename).name: f for f in z.infolist()}
        print("Selected", len(names), "bytes", sum(entries[n].compress_size for n in names))

    def fetch(name):
        p = root / name
        info = entries[name]
        if info.file_size > 256 * 1024**2:
            raise ValueError("Unexpected video size")
        if p.exists() and p.stat().st_size == info.file_size:
            return
        source = Ranges()
        source.start, source.block = tail.start, tail.block
        with zipfile.ZipFile(source) as z:
            source.seek(info.header_offset)
            source.read(info.compress_size + 65536)
            temp = p.with_suffix(".download")
            temp.write_bytes(z.read(info.filename))
            temp.replace(p)
            print(name, info.file_size, flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, names))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    download(p.parse_args().root)
