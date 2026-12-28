import numpy as np
import pytest
from opensight.bev_3d import MetricDepth, cache, fit_plane
from opensight.vision import Detection


def test_known_ground_and_occlusion():
    y, _x = np.mgrid[0:224, 0:392]
    z = 2 / (((y + 0.5) / 224 - 0.5) / 2 + 0.16)
    z[150:200, 150:210] = 2
    plane = fit_plane(z, (392, 196), [Detection("bus", 1, (150, 120, 210, 180))], 90)
    assert plane is not None
    assert plane.xyz(0.5, 0.7)[2] == pytest.approx(2 / 0.26, rel=0.001)
    assert plane.xyz(0.5, 0.1) is None
    assert plane.project((10, 20, 40, 196), (392, 196)) is None
    assert plane.project((100, 80, 150, 130), (392, 196))[0] < 0


def test_invalid_ground():
    for depth in [np.full((224, 392), np.nan), np.full((224, 392), 10.0)]:
        assert fit_plane(depth, (960, 540)) is None


def test_verified_depth():
    pytest.importorskip("onnxruntime")
    cv2 = pytest.importorskip("cv2")
    if not (cache() / "metric-outdoor-s.onnx").exists():
        pytest.skip("prepare depth ONNX")
    from opensight.sample import sample_video

    m = MetricDepth()
    for dense in (False, True):
        c = cv2.VideoCapture(str(sample_video(dense)))
        ok, frame = c.read()
        c.release()
        assert ok
        z = m(frame)
        assert 0 < z.min() < z.max() <= 80
        assert fit_plane(z, (960, 540)) is not None


def test_invalidates_on_ground_loss():
    from opensight.bev_3d import AutoBEV

    y, _ = np.mgrid[0:224, 0:392]
    ground = 2 / (((y + 0.5) / 224 - 0.5) / 2 + 0.16)
    depths = iter([ground, np.full_like(ground, np.nan)])
    bev = AutoBEV(lambda _: next(depths), interval=1, hfov=90)
    im = np.zeros((196, 392, 3), np.uint8)
    assert bev.step(im, []) is not None
    marker = bev.generation
    assert bev.step(im, []) is None
    assert bev.generation > marker
