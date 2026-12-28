"""Regression checks for causal updates, control windows and the actual CPU pipeline."""

import csv
from pathlib import Path

import pytest
from opensight import ConformalTracker
from opensight.pipeline import PIPELINE_ID, Keyframes, Pipeline
from opensight.rules import COLLISION, DWELL, REVERSE, Event, Rules, intersect, resolve
from opensight.traffic import RoadPlane, TrafficSession, profile
from opensight.vision import Detection

ROOT = Path(__file__).resolve().parents[1]


def test_aci_updates_only_future_predictions():
    tracker = ConformalTracker(dt=1, steps=1)
    bank = [[2 * i] for i in range(1, 201)]
    with pytest.raises(ValueError):
        tracker.feedback(True)
    with pytest.raises(ValueError):
        tracker.calibrate(bank, gamma=0)
    assert tracker.calibrate(bank, gamma=0.02) == 196
    frame = tracker.update([(0, 0)])
    assert tracker.feedback(True) > 196
    assert frame.tubes[0][0][-1] == 392
    assert tracker.update([(0, 0)]).tubes[0][0][-1] > 392
    tracker.calibrate(bank)
    with pytest.raises(ValueError):
        tracker.feedback(False)


def test_rank_against_binomial():
    stats = pytest.importorskip("scipy.stats")
    tracker = ConformalTracker(dt=1, steps=1)
    for n in [19, 59, 86, 135, 200, 300, 2000]:
        k = min(n, int(stats.binom.ppf(0.95, n, 0.95)) + 1)
        assert tracker.calibrate([[2 * i] for i in range(1, n + 1)], gamma=0.02) == k


def test_aci_delay_and_interrupted_path():
    s = TrafficSession(RoadPlane(10), [[i] * 20 for i in range(1, 201)], gamma=0.02)
    box = [Detection("car", 1, (1, 2, 40, 50))]
    for _ in range(44):
        s.advance(box, (960, 540))
    assert s.feedback_count == 0
    s.advance([], (960, 540))
    for _ in range(44):
        s.advance(box, (960, 540))
    assert s.feedback_count == 0
    s.advance(box, (960, 540))
    assert s.feedback_count == 1
    for _ in range(50):
        s.advance(box, (960, 540))
    assert s.feedback_count == 1


def test_detector_profile_binding():
    path = ROOT / "assets" / "lk5.json"
    p = RoadPlane(25, sample=True)
    assert len(profile(path, p, PIPELINE_ID, None)) == 135
    with pytest.raises(ValueError):
        profile(path, p, "mobilenet-fpn-035", None)


def test_rules_and_discontinuity():
    assert resolve([COLLISION, DWELL, REVERSE]) == {COLLISION, DWELL, REVERSE}
    with pytest.raises(ValueError):
        Rules({REVERSE})
    rules = Rules({DWELL, REVERSE}, (1, 0), dwell=1.0)
    for i in range(16):
        boxes = [
            Detection("car", 1, (50 - i, 20, 60 - i, 30)),
            Detection("truck", 1, (60, 40, 70, 60)),
        ]
        events = rules.update(i / 10, boxes, (100, 100), (None, {3: 0, 4: 1}, set(), []), False)
    assert Event(REVERSE, (3,)) in events
    assert Event(DWELL, (4,)) in events
    assert not rules.update(2, boxes, (100, 100), (None, {3: 0, 4: 1}, set(), []), False)


def test_ttc_rejects_parallel_departing_and_late_pairs():
    a = (0.2, 0.5, 0.2, 0, 0.1, 0.1)
    assert intersect(a, (0.6, 0.5, -0.2, 0, 0.1, 0.1))[0] == pytest.approx(0.84)
    for vx in (0.2, 0.3, 0.1):
        assert intersect(a, (0.6, 0.5, vx, 0, 0.1, 0.1)) is None
    assert intersect(a, (0.6, 0.9, -0.2, 0, 0.1, 0.1)) is None


def test_window_and_location():
    pytest.importorskip("cv2")
    pytest.importorskip("requests")
    from benchmarks.real.crashes import score

    hit = Event(COLLISION, (1, 2), 0.8, (0.5, 0.5))
    other = Event(COLLISION, (1, 3), 0.3, (0.9, 0.9))
    bounds = (0.4, 0.4, 0.6, 0.6)
    assert score([(6, hit), (9, other), (10, hit)], 10, bounds) == (1, 1, 0, "")
    assert score([(8.5, hit), (9.1, hit)], 10, bounds) == (0, 1, 1, 1.5)


def test_report_rows():
    folder = ROOT / "benchmarks" / "real"
    with (folder / "paths.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({(r["scene"], r["truth"]) for r in rows}) == len(rows) == 479
    assert sum(int(r["covered"]) for r in rows) == 466
    with (folder / "accident.csv").open() as f:
        clips = list(csv.DictReader(f))
    assert len({r["clip"][:11] for r in clips}) == len(clips) == 48
    assert all(0 < float(r["lead_s"]) <= 1.5 for r in clips if int(r["localized"]))
    assert sum(int(r["localized"]) for r in clips) == 20


def test_flow_real_video():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("requests")
    from opensight.sample import sample_video

    cap = cv2.VideoCapture(str(sample_video()))
    frames = [cap.read()[1] for _ in range(6)]
    cap.release()
    # Isolate LK on one manually selected vehicle crop from the real sample.
    flow = Keyframes(lambda image: [Detection("car", 1, (324, 240, 410, 330))])
    positions = [flow(im) for im in frames]
    assert flow.keyframes == 2 and all(positions)
    assert positions[0][0].center != positions[4][0].center
    assert positions[0] == positions[5]


def test_real_onnx_and_rust():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from opensight.realtime import model_path
    from opensight.sample import sample_video

    if not model_path().exists():
        pytest.skip("run python -m opensight.realtime first")
    cap = cv2.VideoCapture(str(sample_video()))
    plane = RoadPlane(25, sample=True)
    bank = profile(ROOT / "assets" / "lk5.json", plane, PIPELINE_ID, None)
    pipe = Pipeline(TrafficSession(plane, bank, gamma=0.02))
    try:
        for _ in range(100):
            boxes, result, _ = pipe.step(cap.read()[1])
            assert boxes
        assert pipe.flow.keyframes == 20
        assert pipe.session.feedback_count > 0
        assert result[2] and result[0].tubes[0][-1][-1] > 0
    finally:
        cap.release()
