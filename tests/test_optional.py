"""Real-model integration. First run downloads the sample and pretrained weights."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from opensight.vision import Detection

ROOT = Path(__file__).resolve().parents[1]


def test_detection_center():
    assert Detection("truck", 0.9, (0, 2, 20, 30)).center == (10, 16)


@pytest.fixture(scope="module")
def sample():
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    pytest.importorskip("requests")
    from opensight.sample import sample_video

    return sample_video()


def test_prompt_validation_and_suppression(sample):
    import cv2
    import torch
    from PIL import Image

    pytest.importorskip("open_clip")
    from opensight.vision import TrafficVision

    torch.set_num_threads(4)
    cap = cv2.VideoCapture(str(sample))
    ok, im = cap.read()
    cap.release()
    assert ok
    rgb = Image.fromarray(im[:, :, ::-1])
    model = TrafficVision(backend="mobileclip")
    from opensight.rules import COLLISION, DWELL, REVERSE, resolve

    assert resolve(["two cars about to collide"], model.matcher) == {COLLISION}
    assert resolve(["car moving against traffic"], model.matcher) == {REVERSE}
    assert resolve(["vehicle waiting in one place"], model.matcher) == {DWELL}
    with pytest.raises(ValueError):
        resolve(["normal traffic"], model.matcher)
    with pytest.raises(ValueError):
        model.classify(rgb, [], [])
    found = model.locate(rgb, ["car", "truck", "pedestrian", "motorbike", "obstacle"])
    assert any(d.label == "car" and d.score > 0 for d in found)
    assert all(0 <= d.xyxy[0] < d.xyxy[2] <= rgb.width for d in found)
    fallback = TrafficVision(backend="torchvision")
    assert fallback.locate(rgb, ["car"])
    assert not fallback.locate(rgb, ["fictional traffic light class"])


def test_cpu_ssl(sample, tmp_path):
    import cv2
    import torch
    from opensight.encoder import Appearance
    from PIL import Image

    folder = tmp_path / "drive"
    folder.mkdir()
    import shutil

    shutil.copyfile(sample, folder / "real.mp4")
    out = tmp_path / "model.pt"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "train/train_ssl.py"),
            str(folder),
            "--smoke",
            "--out",
            str(out),
        ],
        check=True,
        timeout=180,
    )
    checkpoint = torch.load(out, weights_only=True, map_location="cpu")
    assert checkpoint["steps"] == 3 and checkpoint["optimizer"]["state"] and checkpoint["predictor"]
    assert all(torch.isfinite(x).all() for x in checkpoint["encoder"].values())
    cap = cv2.VideoCapture(str(sample))
    ok, image = cap.read()
    cap.release()
    assert ok
    vec = Appearance(out)(
        Image.fromarray(image[:, :, ::-1]),
        [Detection("car", 1, (324, 240, 410, 330)), Detection("car", 1, (749, 253, 836, 323))],
    )
    assert len(vec[0]) == 768 and vec[0] != vec[1]


def test_video(sample, tmp_path):
    import cv2
    from PIL import Image

    pytest.importorskip("imageio_ffmpeg")
    pytest.importorskip("torchvision")
    mp4 = tmp_path / "street.mp4"
    gif = tmp_path / "preview.gif"
    log = tmp_path / "frames.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/demo_video.py"),
            "--backend",
            "torchvision",
            "--limit",
            "45",
            "--output",
            str(mp4),
            "--gif",
            str(gif),
            "--log",
            str(log),
        ],
        check=True,
        timeout=300,
    )
    rows = [json.loads(row) for row in log.read_text().splitlines()]
    assert len(rows) == 45 and any(row["calibrated"] and row["mature"] for row in rows)
    cap = cv2.VideoCapture(str(mp4))
    assert cap.get(7) == 45
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (590, 1280, 3)
    with Image.open(gif) as preview:
        assert preview.n_frames > 1 and preview.width == 720
