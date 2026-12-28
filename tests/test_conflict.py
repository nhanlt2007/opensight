"""Policy separation, causal histories and speed-normalized coverage."""

import math
from pathlib import Path

import numpy as np
import pytest
from opensight import ConformalTracker
from opensight.alerts import COLLISION
from opensight.conflict import LEVELS, ConflictNet, MotionHistory, fuse, peaks
from opensight.metric import error_bank


def test_issue_scale_and_rollback():
    tracker = ConformalTracker.metric(dt=0.1, steps=2)
    # Calibration speed 12 m/s doubles scale relative to a stationary new track.
    paths = [[0.9, 1.1]] * 25
    assert tracker.calibrate(paths, speeds=[12.0] * 25) == pytest.approx(1)
    for bad in ([1.0], [-1.0] * 25, [math.inf] * 25, [math.nan] * 25):
        with pytest.raises(ValueError, match="speed"):
            tracker.calibrate(paths, speeds=bad)
    tube = tracker.update([(2.0, 10.0)]).tubes[0]
    assert [p[2] for p in tube] == pytest.approx([0.45, 0.55])
    with pytest.raises(ValueError, match="speed"):
        ConformalTracker(dt=0.1, steps=2).calibrate(paths, speeds=[1.0] * 25)
    # Re-calibrating without speeds must restore the original API.
    tracker.calibrate(paths)
    assert tracker.update([(2.0, 10.0)]).tubes[0][-1][2] == pytest.approx(1.1)


def test_speed_bank():
    paths, speeds = error_bank(25, with_speed=True)
    assert len(paths) == len(speeds) == 174
    assert all(len(p) == 50 for p in paths)
    assert all(np.isfinite(s) and s >= 0 for s in speeds)


def test_fusion_requires_proximity_and_keeps_ttc_honest():
    contact = {"kind": COLLISION, "ids": (4, 5), "ttc": 0.56, "point": (0.3, 0.7)}
    near = {"point": (0.30, 0.73), "logit": 2.8, "score": 2.8}
    far = {"point": (0.70, 0.73), "logit": 2.8, "score": 2.8}
    assert not fuse([], [contact], "guarded")
    assert not fuse([near], [], "guarded")
    assert not fuse([far], [contact], "guarded")
    event = fuse([near], [contact], "guarded")[0]
    assert event["ttc"] == 0.56 and event["ids"] == (4, 5)
    single = fuse([far], [contact], "balanced")[0]
    assert "ttc" not in single and single["ids"] == ()
    assert single["source"] == "motion"
    assert [len(fuse([near, far], [contact], name)) for name in LEVELS] == [1, 2, 2]


def test_peak_suppression():
    pytest.importorskip("cv2")
    z = np.full((18, 32), -20, dtype=np.float32)
    z[0, 0] = 4
    z[0, 1] = 3
    z[-1, -1] = 2
    result = peaks(z)
    assert len(result) == 2
    assert 0 < result[0]["point"][0] < 0.05
    assert 0.95 < result[1]["point"][1] < 1
    z[10, 10] = np.nan
    assert peaks(z) == []


def test_no_stale_history_on_cuts_and_seeks():
    pytest.importorskip("cv2")
    m = MotionHistory()
    image = np.zeros((144, 256, 3), np.uint8)
    for i in range(8):
        assert m.update(image, i / 10) is None
    assert m.update(image, 0.8).shape == (24, 72, 128)
    assert m.update(image, 0.81) is None
    assert m.update(image + 200, 0.9) is None
    assert not m.history
    assert m.update(image + 200, 1.0) is None
    assert m.update(image, 0.0) is None
    assert not m.history
    assert m.update(image, 2.0) is None


def test_packaged_motion_graph():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    model = ConflictNet()
    assert model.net.get_providers() == ["CPUExecutionProvider"]
    assert model.net.get_inputs()[0].shape[:2] == [1, 24]
    from opensight import conflict

    assert Path(conflict.__file__).with_name("conflict.onnx").is_file()
    # Static input exercises suppression without requiring a download.
    for i in range(11):
        alarms = model.step(np.full((144, 256, 3), 80, np.uint8), i / 10)
        assert not fuse(alarms, [], "guarded")


def test_time_and_space_are_both_required():
    from benchmarks.real.report import interval

    assert interval(0, 66)[1] > 0.05
    assert interval(64, 64)[0] < 1
    with pytest.raises(ValueError):
        interval(5, 4)
    pytest.importorskip("cv2")
    from opensight.rules import Event

    from benchmarks.real.crashes import score

    events = [
        (5.5, Event(COLLISION, (), point=(0.4, 0.4))),
        (9.0, Event(COLLISION, (), point=(0.9, 0.9))),
        (10.0, Event(COLLISION, (), point=(0.4, 0.4))),
    ]
    assert score(events, 10.0, (0.3, 0.3, 0.5, 0.5)) == (1, 1, 0, "")
    events.append((8.5, Event(COLLISION, (), point=(0.3, 0.5))))
    assert score(events, 10.0, (0.3, 0.3, 0.5, 0.5)) == (1, 1, 1, 1.5)


def test_multiscale_graph_is_causal_and_repeatable():
    pytest.importorskip("onnxruntime")
    cv2 = pytest.importorskip("cv2")

    from opensight.realtime import world_path

    sample = world_path().parent / "MVI_40191.mp4"
    if not sample.is_file():
        pytest.skip("Prepare the highway sample")
    capture = cv2.VideoCapture(str(sample))
    left, right = ConflictNet(), ConflictNet()
    seen = 0
    try:
        for i in range(42):
            ok, frame = capture.read()
            assert ok
            first = left.step(frame, i / 25)
            # Omitting frames that are not sampled must leave results unchanged.
            if right.history.due is None or i / 25 + 1e-6 >= right.history.due:
                assert first == right.step(frame, i / 25)
            else:
                assert not first
            seen += len(first)
    finally:
        capture.release()
    assert seen > 0
