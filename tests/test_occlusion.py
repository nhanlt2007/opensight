"""Short occlusion, competing IDs and isolation from metric observations."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
from opensight.occlusion import Bridge, adjust_pairs, motion_adjustment
from opensight.participants import ImageTracks, proposals
from opensight.pipeline import propagate
from opensight.vision import Detection


def moving_frame(dx):
    cv2 = pytest.importorskip("cv2")
    frame = np.zeros((120, 200), np.uint8)
    for x in range(40, 81, 7):
        for y in range(30, 71, 7):
            cv2.circle(frame, (x + dx, y), 2, 90 + x + y, -1)
    return frame


def sequence():
    t = ImageTracks(recover=True)
    b = Bridge()
    for i in range(4):
        ts = 0.05 * i
        rows = [("car", 0.8, 0.2 + 0.01 * i, 0.25, 0.4 + 0.01 * i, 70 / 120)]
        visible = t.update(ts, rows)
        assert not b.extend(ts, moving_frame(2 * i), t, visible, rows)
    return t, b


def test_indexed_flow_preserves_original_index_after_failed_box():
    boxes = [Detection("car", 0.5, (150, 80, 175, 100)), Detection("car", 0.9, (40, 30, 80, 70))]
    result = propagate(moving_frame(0), moving_frame(2), boxes, indexed=True)
    assert [i for i, _ in result] == [1]
    assert result[0][1].xyxy[0] == pytest.approx(42, abs=0.5)


def test_gap_carries_id_without_recursive_history_or_metric_evidence():
    tracker, bridge = sequence()
    before = list(tracker.history[1])
    for n in (4, 5, 6):
        rows = []
        visible = tracker.update(n * 0.05, rows)
        assert bridge.extend(n * 0.05, moving_frame(2 * n), tracker, visible, rows) == {1}
        assert visible == {1: 0}
        assert rows[0][2] == pytest.approx(0.2 + 0.01 * n, abs=0.005)
        assert list(tracker.history[1]) == before
    assert not bridge.extend(0.35, moving_frame(14), tracker, tracker.update(0.35, []), [])
    assert not bridge.extend(0.4, moving_frame(16), tracker, tracker.update(0.4, []), [])


@pytest.mark.parametrize("ts", [0.12, 0.15, 0.46])
def test_seek_or_timeout_drops_bridge(ts):
    tracker, bridge = sequence()
    assert not bridge.extend(ts, moving_frame(8), tracker, tracker.update(ts, []), [])


def test_dropped_texture_and_duplicate_detection_are_not_a_second_vehicle():
    for rows in ([], [("car", 0.7, 0.24, 0.25, 0.44, 70 / 120)]):
        tracker, bridge = sequence()
        frame = moving_frame(8)
        if not rows:
            frame[:] = 0
        visible = tracker.update(0.2, rows)
        assert not bridge.extend(0.2, frame, tracker, visible, rows)
        assert len(visible) == len(rows)


def test_occluder_extends_gap_only_until_timeout():
    tracker, bridge = sequence()
    for i in range(4, 10):
        ts = i * 0.05
        rows = [("car", 0.95, 0.37 + 0.01 * i, 0.25, 0.57 + 0.01 * i, 70 / 120)]
        visible = tracker.update(ts, rows)
        hidden = bridge.extend(ts, moving_frame(2 * i), tracker, visible, rows)
        assert (1 in hidden) == (i < 9)


def test_projected_sample_never_mutates_observed_history():
    a = deque([(0, 0.2, 0.5, 0.1, 0.1), (0.1, 0.24, 0.5, 0.1, 0.1), (0.2, 0.28, 0.5, 0.1, 0.1)])
    b = deque([(0, 0.6, 0.5, 0.1, 0.1), (0.1, 0.56, 0.5, 0.1, 0.1), (0.3, 0.48, 0.5, 0.1, 0.1)])
    tracker = SimpleNamespace(last=0.3, history={1: a, 2: b})
    rows = [("car", 0.9, 0.27, 0.45, 0.37, 0.55), ("car", 0.9, 0.43, 0.45, 0.53, 0.55)]
    p = proposals(tracker, {1: 0, 2: 1}, rows, [], {1})
    assert len(p) == 1 and p[0]["image_ids"] == (1, 2)
    assert a[-1][0] == 0.2 and len(a) == 3


def candidate(ids, history=0.2, cosine=0.0):
    return {
        "geometry": {
            "closing": 3.0,
            "alignment": 0.9,
            "miss_widths": 0.1,
            "size_ratio": 0.5,
            "residual": 0.1,
            "persistence": history,
            "drift": 0.02,
            "approach_s": 0.5,
        },
        "point": (0.5, 0.5),
        "slower_speed": 1.0,
        "heading_cosine": cosine,
        "evidence": 1.0,
        "bridged_ids": ids,
    }


def test_two_projected_tracks_and_unstable_pair_are_excluded():
    d = {"image_pairs": [candidate([1, 2]), candidate([1], 0.04), candidate([1])]}
    adjust_pairs(d, [], 0.0)
    (pair,) = d["image_pairs"]
    assert pair["bridged_ids"] == [1]
    assert pair["evidence"] == pytest.approx(0.65)


@pytest.mark.parametrize(
    ("shift", "heading", "expected"), [(0.0, 0.0, 1.8), (0.3, 0.0, 1.0), (0.0, 0.98, 1.0)]
)
def test_crossing_bonus_needs_stable_camera_and_separate_headings(shift, heading, expected):
    p = candidate([], cosine=heading)
    adjust_pairs({"image_pairs": [p]}, [{"point": (0.5, 0.5), "support": 1.0}], shift)
    assert p["evidence"] == expected


def test_single_peak_cannot_get_motion_bonus():
    s = {
        "prior": False,
        "support": 3.0,
        "margin": 2.0,
        "background_penalty": 0.0,
        "counterflow": 0.0,
    }
    assert motion_adjustment(s, 0.0, 0.0) == 0.0
    s["prior"] = True
    assert motion_adjustment(s, 0.2, 0.0) < 0
    assert motion_adjustment(s, 0.05, 0.0) > 0


def test_rollback_rejects_other_policies(capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    for option in (
        "--v09",
        "--legacy-pairs",
        "--dashcam",
        "--no-participants",
        "--no-social",
        "--context",
    ):
        with pytest.raises(SystemExit):
            main(["guard", "--source", "traffic.mp4", "--v10", option])
        assert "--v10 requires" in capsys.readouterr().err


def test_pair_only_filter_keeps_non_collision_warnings_and_evidence():
    pytest.importorskip("cv2")
    from opensight.alerts import COLLISION
    from opensight.guard import require_pair

    valid = {"kind": COLLISION, "source": "image_pair", "image_ids": [1, 2]}
    other = {"kind": "wrong_way"}
    row = {
        "alerts": [
            valid,
            dict(valid, image_ids=[1, 1]),
            {"kind": COLLISION, "source": "localized_motion"},
            other,
        ],
        "image_pairs": [valid],
    }
    require_pair(row)
    assert row["require_pair"] and row["alerts"] == [valid, other]
    assert row["image_pairs"] == [valid]


def test_require_pair_rejects_dashcam(capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "traffic.mp4", "--require-pair", "--dashcam"])
    assert "--require-pair requires" in capsys.readouterr().err


def test_parallel_depth_reuses_prediction_and_handles_resize():
    from opensight.bev_3d import AutoBEV

    def forbidden(_):
        raise AssertionError("The depth branch ran twice")

    bev = AutoBEV(forbidden, interval=25, hfov=90)
    frame = np.zeros((196, 392, 3), np.uint8)
    y, _ = np.mgrid[0:224, 0:392]
    depth = 2 / (((y + 0.5) / 224 - 0.5) / 2 + 0.16)
    assert bev.needs_depth(frame)
    assert bev.step(frame, [], prediction=depth) is not None
    for _ in range(4):
        assert not bev.needs_depth(frame)
        bev.step(frame, [])
    assert not bev.needs_depth(frame)
    assert bev.needs_depth(frame[::2, ::2])


def test_parallel_and_serial_reports_agree_on_real_frames():
    pytest.importorskip("onnxruntime")
    cv2 = pytest.importorskip("cv2")
    from opensight.bev_3d import cache
    from opensight.metric import MetricSession
    from opensight.realtime import world_path
    from opensight.sample import sample_video

    if not world_path().is_file() or not (cache() / "metric-outdoor-s.onnx").is_file():
        pytest.skip("prepare both ONNX models")
    cap = cv2.VideoCapture(str(sample_video()))
    serial = MetricSession(25)
    parallel = MetricSession(25, serial.flow.detector, serial.bev.depth, parallel_depth=True)
    try:
        for i in range(32):
            ok, image = cap.read()
            assert ok
            assert serial.step(image, i / 25)[0] == parallel.step(image, i / 25)[0]
    finally:
        cap.release()
        serial.close()
        parallel.close()
    assert parallel.depth_worker is None


def test_continuous_flow_extension_requires_a_partial_occluder():
    tracker, bridge = sequence()
    bridge.extended = True
    ts = 0.20
    rows = [("car", 0.8, 0.24, 0.25, 0.44, 70 / 120)]
    visible = tracker.update(ts, rows)
    bridge.extend(ts, moving_frame(8), tracker, visible, rows)
    for i in range(5, 14):
        ts = i / 20
        rows = [("car", 0.95, 0.37 + 0.01 * i, 0.25, 0.57 + 0.01 * i, 70 / 120)]
        visible = tracker.update(ts, rows)
        hidden = bridge.extend(ts, moving_frame(2 * i), tracker, visible, rows)
        assert (1 in hidden) == (i < 13)
        assert tracker.history[1][-1][0] == 0.20


def test_advance_support_ends_at_half_a_second():
    tracker, bridge = sequence()
    bridge.extended = bridge.occluded = True
    for i in range(4, 6):
        ts = i / 20
        rows = [("car", 0.8, 0.20 + 0.01 * i, 0.25, 0.40 + 0.01 * i, 70 / 120)]
        visible = tracker.update(ts, rows)
        bridge.extend(ts, moving_frame(2 * i), tracker, visible, rows)
    for i in range(6, 17):
        ts = i / 20
        rows = [("car", 0.95, 0.366 + 0.01 * i, 0.25, 0.566 + 0.01 * i, 70 / 120)]
        visible = tracker.update(ts, rows)
        hidden = bridge.extend(ts, moving_frame(2 * i), tracker, visible, rows)
        assert (1 in hidden) == (i <= 15)
        if i <= 15:
            assert tracker.history[1][-1][0] == 0.25
