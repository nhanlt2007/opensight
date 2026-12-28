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
