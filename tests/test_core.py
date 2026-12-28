import math
import random

import pytest
from opensight import ConformalTracker


@pytest.mark.parametrize(
    "kw", [{"dt": 0}, {"alpha": 1}, {"steps": 0}, {"gate": math.nan}, {"radius": -1}]
)
def test_invalid(kw):
    with pytest.raises(ValueError):
        ConformalTracker(**kw)


def test_calibration():
    tracker = ConformalTracker(dt=1, steps=2)
    assert tracker.update([(1, 1)]).tubes[0][0][2] is None
    with pytest.raises(ValueError):
        tracker.calibrate([[1, 1]] * 18)
    assert tracker.calibrate([[2, 5 * i] for i in range(1, 21)]) == 20
    with pytest.raises(ValueError):
        tracker.calibrate([[1, math.nan]] * 25)
    tracker.reset()
    assert tracker.update([(0, 0)]).tubes == [[(0, 0, 40), (0, 0, 100)]]


def test_crossing():
    tracker = ConformalTracker(dt=0.1, steps=30, radius=1)
    for i in range(61):
        pts = [(i, 0), (100 - i, 0.5)]
        frame = tracker.update(pts if i % 2 == 0 else pts[::-1])
        if i == 30:
            a, b, ttc, risk = frame.risks[0]
            assert (a, b) == (1, 2)
            assert ttc == pytest.approx(1.90, abs=0.02)
            assert 0 < risk <= 1
    assert frame.tracks[0][3] == pytest.approx(10, abs=0.02)
    assert frame.risks == []


def test_stress():
    rng = random.Random(81)
    tracker = ConformalTracker(gate=5)
    for i in range(36):
        pts = [(20 * (j % 32) + i + rng.gauss(0, 0.1), 20 * (j // 32)) for j in range(512)]
        rng.shuffle(pts)
        frame = tracker.update([] if i in (8, 9, 20) else pts + [(math.inf, 1), (0, math.nan)])
        assert len(frame.tracks) == 512
        assert all(math.isfinite(x) for t in frame.tracks for x in t)
    assert frame.tracks[-1][0] == 512


def test_snapshot_and_capacity():
    tracker = ConformalTracker()
    old = tracker.update([(1, 2)])
    with pytest.raises(ValueError):
        tracker.update([(0, 0)] * 2049)
    assert tracker.update([]).tracks[0][-1] == 1
    assert old.tracks[0][-1] == 0


def test_appearance_preserves_identity_on_reversal():
    tracker = ConformalTracker(dt=0.1, steps=25, radius=0.1, gate=7)
    for i in range(41):
        x = -abs(20 - i) - 0.1
        pts = [(x, 0), (-x, 0)]
        features = [[1, 0], [0, 1]]
        if i % 2:
            pts.reverse()
            features.reverse()
        snapshot = tracker.update_features(pts, features)
        assert snapshot.matches == ([1, 0] if i % 2 else [0, 1])
    assert snapshot.tracks[0][1] < 0


def test_reject_corrupt_features():
    t = ConformalTracker()
    for features in [[], [[math.nan]], [[0, 0]]]:
        with pytest.raises(ValueError):
            t.update_features([(0, 0)], features)
    assert t.update([(math.nan, 3), (0, 0)]).matches == [1]
    assert t.update([]).matches == [None]


def test_overlaps_are_separate_from_ttc():
    t = ConformalTracker(dt=0.1, steps=20, radius=1)
    assert t.update([(0, 0), (8, 0)]).overlaps == []
    t.calibrate([[4] * 20] * 19)
    snapshot = t.update([(0, 0), (8, 0)])
    assert snapshot.risks == []
    assert snapshot.overlaps == [(1, 2, 0.1)]


def test_calibration_guard_and_alert_logic():
    from pathlib import Path

    from opensight.traffic import RoadPlane, TrafficSession, profile
    from opensight.vision import Detection

    p = RoadPlane(25, True)
    path = Path(__file__).resolve().parents[1] / "assets/mvi40191.json"
    with pytest.raises(ValueError):
        profile(path, RoadPlane(30, True), "mobilenet-fpn-035", None)
    with pytest.raises(ValueError):
        profile(path, p, "mobilenet-fpn-035", "new-encoder")
    with pytest.raises(ValueError):
        TrafficSession(p, [[0.0] * 50] * 19)
    session = TrafficSession(RoadPlane(25), [[j / 100] * 50 for j in range(1, 31)])
    for i in range(31):
        pts = [(100 + i, 100), (220 - i, 100)]
        boxes = [Detection("car", 1, (x - 5, y - 10, x + 5, y)) for x, y in pts]
        result, _, _, alerts = session.advance(boxes, (960, 540))
    assert alerts and 0 < alerts[0][2] < 1.5
    assert result.overlaps[0][2] <= alerts[0][2] + 0.04
    assert not session.advance([], (960, 540))[3]
