"""Network-free integration tests. Optional dependencies are skipped on core-only builds."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
from opensight.vision import Detection, OpenVocabulary

ROOT = Path(__file__).resolve().parents[1]


def test_detection_center():
    assert Detection("truck", 0.9, (0, 2, 20, 30)).center == (10, 16)


def test_prompt_validation_and_suppression():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    image = pytest.importorskip("PIL.Image")
    from types import SimpleNamespace

    class Inputs(dict):
        def to(self, device):
            return self

    model = OpenVocabulary.__new__(OpenVocabulary)
    model.device = "cpu"
    model.processor = lambda **kwargs: Inputs()
    model.model = lambda: SimpleNamespace(
        logits=torch.tensor([[[0.0, 5.0], [0.0, 4.0], [-5.0, -4.0]]]),
        pred_boxes=torch.tensor(
            [[[0.5, 0.5, 0.2, 0.4], [0.5, 0.5, 0.2, 0.4], [0.2, 0.2, 0.1, 0.1]]]
        ),
    )
    im = image.new("RGB", (200, 100))
    with pytest.raises(ValueError):
        model.locate(im, [])
    result = model.locate(im, ["car", "truck"])
    assert len(result) == 1
    assert result[0].label == "truck"
    assert result[0].xyxy == pytest.approx([80, 30, 120, 70])


def test_cpu_ssl(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    path = tmp_path / "encoder.pt"
    subprocess.run(
        [sys.executable, str(ROOT / "train/train_ssl.py"), "--smoke", "--out", str(path)],
        check=True,
        timeout=120,
    )
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    assert checkpoint["steps"] == 3
    assert all(torch.isfinite(x).all() for x in checkpoint["encoder"].values())


def test_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    if not importlib.util.find_spec("imageio_ffmpeg"):
        pytest.skip("Install the video extra")
    path = tmp_path / "test.mp4"
    subprocess.run(
        [sys.executable, str(ROOT / "examples/demo_video.py"), "--output", str(path)],
        check=True,
        timeout=90,
    )
    cap = cv2.VideoCapture(str(path))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 94
        cap.set(cv2.CAP_PROP_POS_FRAMES, 58)
        ok, frame = cap.read()
        assert ok and frame.shape == (460, 1280, 3)
        assert frame[76, 660, 2] > 200
    finally:
        cap.release()
