import pytest
from opensight.pipeline import Keyframes
from opensight.realtime import WORLD_LABELS, WorldDetector, world_path


def test_world_clip():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    if not world_path().exists():
        pytest.skip("prepare YOLO-World ONNX")
    from opensight.sample import sample_video

    m = WorldDetector()
    assert list(m.labels.values()) == list(WORLD_LABELS)
    assert "fallen cargo" in m.labels.values()
    pipe = Keyframes(m)
    c = cv2.VideoCapture(str(sample_video()))
    for _ in range(20):
        boxes = pipe(c.read()[1])
        assert len(boxes) > 2
        assert all(b.label in WORLD_LABELS and b.score > 0.15 for b in boxes)
    c.release()
    assert pipe.keyframes == 4
