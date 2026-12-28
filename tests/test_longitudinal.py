"""Brake timing, short occlusion, and fixed-camera verification."""

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from opensight import ConformalTracker
from opensight.conflict import fuse
from opensight.longitudinal import Longitudinal, associate
from opensight.vision import Detection

PLANE = SimpleNamespace(height=2, coeff=np.array([0.0, 0.5, 0.0]), focal=0.8, aspect=1.7)


def test_rear_metric_only_and_no_stale_ids():
    with pytest.raises(ValueError, match="metric"):
        ConformalTracker().update([]).rear_conflicts({})
    t = ConformalTracker.metric(dt=0.04, steps=50)
    for i in range(32):
        f = t.update([(0, 12 + i * 0.6), (0, 36 + i * 0.28)])
    for bad in [-1, 11, math.nan]:
        with pytest.raises(ValueError):
            f.rear_conflicts({1: bad})
    candidates = f.rear_conflicts({1: 0, 2: 0})
    assert len(candidates) == 1
    a, b, eta, gap, speed, x, z = candidates[0]
    assert (a, b) == (1, 2) and 0 < eta < 1.5 and x == pytest.approx(0)
    assert eta == pytest.approx(gap / speed) and z > 28
    assert not f.rear_conflicts({2: 0})
    assert not t.update([(0, 31.2)]).rear_conflicts({1: 0, 2: 0})


def scene(guard, i, missing=False, brake=0, label="car", offset=0, initial=6):
    ts = i / 25
    tracks = [
        (1, 0, 10 + 14 * ts, 0, 14, 0, 0, 0),
        (
            2,
            0,
            24 + offset + initial * ts - 0.5 * brake * ts**2,
            0,
            initial - brake * ts,
            0,
            -brake,
            int(missing),
        ),
    ]
    boxes = [Detection(label, 0.9, (100 + i, 90, 120 + i, 115)) for _ in tracks]
    live = {1: 0} if missing else {1: 0, 2: 1}

    def contacts(eligible):
        if len(eligible) < 2:
            return []
        return [(1, 2, 1.225 - ts, 9.8 - 8 * ts, 8, 0, 25)]

    f = SimpleNamespace(tracks=tracks, rear_conflicts=contacts)
    return guard.step(f, live, boxes, PLANE, (960, 540), ts)


def test_confirm_reacquisition_only_after_return():
    g = Longitudinal(25)
    for i in range(12):
        pairs, _ = scene(g, i)
    assert pairs and not pairs[0]["reacquired"]
    for i in (12, 13, 14):
        assert scene(g, i, missing=True) == ([], [])
    pairs, _ = scene(g, 15)
    assert pairs[0]["reacquired"]
    assert pairs[0]["ttc"] == pytest.approx(0.625)
    assert not scene(g, 16, offset=10)[0]
    assert g.step(None, {}, [], None, None, 1) == ([], [])
    assert not g.pairs and not g.history


def test_timeout_class_change_and_clock_reset():
    g = Longitudinal(25)
    for i in range(12):
        scene(g, i)
    for i in range(12, 19):
        scene(g, i, missing=True)
    assert not scene(g, 19)[0]
    for i in range(20, 29):
        scene(g, i)
    assert not scene(g, 29, label="pedestrian")[0]
    assert not scene(g, 0)[0]


def test_hard_braking_requires_sustained_deceleration():
    g = Longitudinal(25)
    for i in range(18):
        pairs, events = scene(g, i, brake=6, initial=12)
        if i < 12:
            assert not events
    assert len(events) == 1 and events[0]["ids"] == (2,)
    assert events[0]["deceleration_mps2"] == pytest.approx(6)
    assert pairs[0]["lead_brake_mps2"] == pytest.approx(6)
    g = Longitudinal(25)
    assert not any(scene(g, i)[1] for i in range(25))


def test_brake_corroboration_requires_motion_and_geometry():
    peak = {
        "score": 1.1,
        "prior": 0.7,
        "point": (0.5, 0.5),
        "braking_rank": 0.2,
        "braking_rank_prior": 0.1,
    }
    pair = {
        "point": (0.48, 0.5),
        "ids": (1, 2),
        "ttc": 0.8,
        "closing_mps": 1.5,
        "lead_brake_mps2": 6,
    }
    assert not fuse([peak], [], "guarded")
    associate([peak], [dict(pair, point=(0.1, 0.5))])
    assert "rear_pair" not in peak
    other = dict(peak, score=0.9)
    associate([other, peak], [pair])
    assert "rear_pair" not in other
    (event,) = fuse([peak], [], "guarded")
    assert event["source"] == "motion+rear" and event["ttc"] == 0.8 and event["ids"] == (1, 2)
    assert not fuse([dict(peak, braking_rank=-1)], [], "guarded")
    assert not fuse([dict(peak, rear_pair=dict(pair, lead_brake_mps2=0))], [], "guarded")


def test_motion_only_never_implies_rear_ttc():
    peak = {
        "score": 3.0,
        "prior": 3.0,
        "point": (0.4, 0.5),
        "braking_rank": 5,
        "braking_rank_prior": 4,
    }
    (event,) = fuse([peak], [], "guarded")
    assert event["source"] == "motion+verification" and not event["ids"] and "ttc" not in event


def test_braking_graph():
    from opensight import context

    graph = Path(context.__file__).with_name("braking.onnx")
    assert (
        hashlib.sha256(graph.read_bytes()).hexdigest()
        == "0c79e991638e57652b32da26c77f31b36cff3c1dfe48f63f9811fb77406a7215"
    )


def test_guarded_ablation_on_video():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    from opensight.bev_3d import cache
    from opensight.metric import MetricSession
    from opensight.realtime import world_path
    from opensight.sample import sample_video

    if not world_path().exists() or not (cache() / "metric-outdoor-s.onnx").exists():
        pytest.skip("Prepare ONNX models")
    cap = cv2.VideoCapture(str(sample_video()))
    current = MetricSession(cap.get(5))
    old = MetricSession(cap.get(5), current.flow.detector, legacy=True)
    checked = 0
    try:
        for _ in range(50):
            ok, im = cap.read()
            assert ok
            ts = cap.get(0) / 1000
            a = current.step(im, ts)[0]
            b = old.step(im, ts)[0]
            assert a["tracks"] == b["tracks"]
            assert a["rear_verification"] and not b["rear_verification"]
            previous = [
                {
                    k: v
                    for k, v in peak.items()
                    if k
                    not in ("braking_rank", "braking_rank_prior", "rear_pair", "road_verification")
                }
                for peak in a["motion_peaks"]
            ]
            assert previous == b["motion_peaks"]
            checked += sum("braking_rank" in p for p in a["motion_peaks"])
        assert checked
    finally:
        cap.release()
        current.close()
        old.close()


def test_real_imm_bridge_with_dropped_observations():
    tracker = ConformalTracker.metric(dt=0.04, steps=50, max_missing=5)
    guard = Longitudinal(25)
    results = []
    for i in range(42):
        positions = [(0, 10 + i * 0.6), (0, 32 + i * 0.24)]
        if i in (33, 34):
            positions.pop()
        frame = tracker.update(positions)
        live = {s[0]: j for s, j in zip(frame.tracks, frame.matches) if j is not None}
        boxes = [Detection("car", 0.9, (100 + i, 90, 120 + i, 115)) for _ in positions]
        pairs, events = guard.step(frame, live, boxes, PLANE, (960, 540), i / 25)
        assert not events
        results.append(pairs)
    assert results[32] and not results[33] and not results[34]
    assert results[35][0]["reacquired"]
    assert results[35][0]["ttc"] < results[32][0]["ttc"]
    assert not results[36][0]["reacquired"]


def test_final_graph_and_weak_rear_gate():
    from opensight import context

    graph = Path(context.__file__).with_name("road.onnx")
    assert (
        hashlib.sha256(graph.read_bytes()).hexdigest()
        == "1f6abb88813d3fea5304ce5ab80702f2766d766d58d4266e502eb6b68f9e808b"
    )
    peak = {
        "score": 0.7,
        "prior": 0.7,
        "point": (0.5, 0.5),
        "braking_rank": 1.2,
        "braking_rank_prior": 0.1,
        "road_verification": True,
    }
    pair = {
        "point": (0.48, 0.5),
        "ids": (1, 2),
        "ttc": 0.8,
        "closing_mps": 1.5,
        "lead_brake_mps2": 6,
    }
    assert not fuse([peak], [], "guarded")
    associate([peak], [pair])
    assert fuse([peak], [], "guarded")[0]["source"] == "motion+rear"
    assert not fuse([dict(peak, braking_rank_prior=-4)], [], "guarded")
