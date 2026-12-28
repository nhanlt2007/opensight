"""Short-gap association, extra crop coordinates and causal motion confirmation."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from opensight.alerts import COLLISION
from opensight.approach import Approach, Background, LocalEvidence, combine
from opensight.participants import ImageTracks, Participants, rank
from opensight.realtime import CpuDetector
from opensight.visibility import Detail, _duplicate, _target, signatures
from opensight.vision import Detection


def box(x):
    return ("car", 0.85, x - 0.04, 0.36, x + 0.04, 0.44)


def interrupted(recover=True, dt=0.42, color=(22, 85, 130)):
    observer = ImageTracks(recover=recover)
    for i in range(4):
        assert observer.update(0.05 * i, [box(0.4 + i * 0.01)], {0: (22, 85, 130)}) == {1: 0}
    for t in (0.25, 0.35, 0.45):
        assert not observer.update(t, [])
    links = observer.update(0.15 + dt, [box(0.43 + 0.2 * dt)], {0: color} if color else {})
    return links, observer.reacquired


def test_rejoin_requires_appearance_scale_and_recent_motion():
    assert interrupted() == ({1: 0}, {1})
    assert interrupted(False) == ({2: 0}, set())
    assert interrupted(dt=0.53) == ({2: 0}, set())
    assert interrupted(color=None) == ({2: 0}, set())
    assert interrupted(color=(255, 255, 255)) == ({2: 0}, set())


def test_merge_does_not_reuse_one_detection_twice():
    mem = ImageTracks(recover=True)
    for i in range(4):
        mem.update(
            i / 20, [box(0.35 + 0.01 * i), box(0.55 - 0.01 * i)], {0: (1, 1, 1), 1: (240, 240, 240)}
        )
    assert len(mem.update(0.2, [box(0.4)], {0: (1, 1, 1)})) == 1
    links = mem.update(0.3, [box(0.49), box(0.41)], {1: (1, 1, 1), 0: (240, 240, 240)})
    assert links == {1: 1, 2: 0}
    assert len(mem.update(0.01, [box(0.4)])) == 1
    assert 1 not in mem.history and 2 not in mem.history


def test_detail_does_not_change_detector_threshold():
    detector = CpuDetector.__new__(CpuDetector)
    detector.threshold = 0.16
    detector._detect = lambda frame, threshold: threshold
    assert detector.detail(None) == pytest.approx(0.104)
    assert detector(None) == 0.16


def test_small_cluster_and_motion_priority():
    rows = [box(0.71), box(0.29), box(0.31)]
    assert _target(rows, [])[0] in (0.29, 0.31)
    assert _target([], [{"logit": 1, "point": (0.2, 0.7), "score": 0.9}]) == (0.2, 0.7)
    assert _duplicate((0.1, 0.1, 0.3, 0.3), (0.12, 0.1, 0.3, 0.31))
    assert not _duplicate((0.1, 0.1, 0.3, 0.3), (0.2, 0.1, 0.4, 0.3))


def test_crop_coordinates_and_duplicate_suppression():
    image = np.full((300, 600, 3), (10, 140, 200), np.uint8)

    def detect(crop):
        assert crop.shape[:2] == (102, 204)
        return [
            Detection("car", 0.2, (92, 41, 112, 61)),
            Detection("car", 0.18, (93, 42, 113, 62)),
            Detection("car", 0.9, (0, 20, 15, 50)),
        ]

    crop = Detail(detect)
    rows = crop.step(0, image, [], [], image[:, :, 0])
    assert len(rows) == 1 and rows[0][2:] == pytest.approx(
        (290 / 600, 116 / 300, 310 / 600, 136 / 300)
    )
    assert signatures(rows, image) == {0: (10.0, 140.0, 200.0)}
    assert crop.count == 1
    assert not crop.step(0.1, image[:80], [], [], image[:80, :, 0])


def test_recovery_never_emits_unobserved_vehicles():
    branch = Participants(lambda _: [], enhanced=True)
    image = np.zeros((120, 240, 3), np.uint8)
    for i in range(4):
        boxes = [
            Detection("car", 0.8, (42 + i * 5, 50, 66 + i * 5, 70)),
            Detection("bus", 0.9, (94, 50, 125, 70)),
        ]
        branch.step(i * 0.1, image, image[:, :, 0], boxes, {}, [], True, 1.5)
    info, event = branch.step(0.4, image, image[:, :, 0], boxes[:1], {}, [], True, 1.5)
    assert len(info["image_tracks"]) == 1 and not event and not info["image_pairs"]


def test_window_resets_across_cuts_and_reports_finite_edges():
    pytest.importorskip("cv2")
    bank = Approach()
    model = LocalEvidence()
    peaks = [{"point": (0.0, 1.0), "score": 2.0, "logit": 1.0}]
    history = [np.zeros((3, 72, 128), np.float32)] * 8
    for t, n in ((0, 0), (0.1, 1), (0.2, 2), (1, 0)):
        _, features = bank.extract(t, peaks, history)[0]
        assert len(features) == 55 and features[5] == n
        assert np.isfinite(rank(model.model, features))
    assert not bank.extract(1.2, peaks, []) and not bank.recent
    fake = SimpleNamespace(
        history=SimpleNamespace(prev=np.zeros((144, 256), np.uint8)),
        zoom=SimpleNamespace(history=history),
    )
    _, samples = model.measure(0.0, peaks, fake)
    assert len(samples) == 1 and len(model.history) == 1
    fake.zoom.history = []
    assert model.measure(0.1, [], fake) == (0.0, []) and not model.history


def test_widespread_change_and_clock_reset():
    pytest.importorskip("cv2")
    bg = Background()
    a = np.zeros((144, 256), np.uint8)
    b = np.full_like(a, 120)
    assert bg.update(a, 0) == 0
    assert bg.update(b, 0.1) == 1
    assert bg.update(a, 0.05) == 0


def test_suppression_and_no_fabricated_ttc():
    at = (0.2, 0.3)
    peak = {"point": at, "support": 3.0}
    details = {"image_pairs": []}
    other = {"kind": "obstacle", "ids": [1]}
    event, also = combine([other], details, 0, [peak, peak], 1.5)
    assert event["source"] == "localized_motion" and event["ids"] == () and "ttc" not in event
    assert also == other and combine([other], details, 0.6, [peak], 1.5) == [other]
    json.dumps(event, allow_nan=False)


def test_one_confirmation_per_pair_and_distance_gate():
    pair = {"point": (0.4, 0.4), "image_ids": (2, 3), "ids": (), "confirmed": True, "evidence": 2}
    points = [{"point": p, "support": 1.0} for p in ((0.41, 0.4), (0.46, 0.4), (0.7, 0.4))]
    old = {
        "point": (0.7, 0.4),
        "kind": COLLISION,
        "source": "motion+rear",
        "ids": (9, 10),
        "ttc": 0.45,
    }
    first, second = combine([old], {"image_pairs": [pair]}, 0.0, points, 1.5)
    assert first["source"] == "image_pair" and first["image_ids"] == (2, 3) and "ttc" not in first
    assert second["ids"] == (9, 10) and second["ttc"] == 0.45
    assert "local_support" not in old
    assert combine([], {"image_pairs": [pair]}, 0.0, points[-1:], 1.5) == []


def test_dim_motion_needs_two_distinct_nearby_tracks():
    from opensight.approach import verify_visibility

    event = {"kind": COLLISION, "point": (0.4, 0.4), "ids": ()}
    dark = np.full((16, 16), 64, np.uint8)
    a, b, far = ({"id": i, "box": box(x)[2:]} for i, x in enumerate((0.35, 0.47, 0.55)))
    for tracks in ([], [a], [a, a], [a, far]):
        assert verify_visibility([event], tracks, dark) == ([], [event])
    assert verify_visibility([event], [a, b], dark) == ([event], [])
    assert verify_visibility([event], [], dark + 1) == ([event], [])
    assert event["ids"] == () and "image_ids" not in event


def test_dark_scene_keeps_existing_pair_and_unrelated_alerts():
    from opensight.approach import verify_visibility

    events = [
        {"kind": COLLISION, "ids": (1, 2)},
        {"kind": COLLISION, "image_ids": (3, 4)},
        {"kind": "obstacle"},
    ]
    assert verify_visibility(events, [], np.zeros((16, 16), np.uint8)) == (events, [])


def test_legacy_switch_rejects_conflicting_options(capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    for other in ("--no-participants", "--dashcam", "--no-social", "--context"):
        with pytest.raises(SystemExit):
            main(["guard", "--source", "file.mp4", "--legacy-pairs", other])
        assert "--legacy-pairs requires" in capsys.readouterr().err


def test_strong_pair_survives_busy_background_only_with_local_support():
    pair = {
        "point": (0.4, 0.4),
        "image_ids": (1, 3),
        "ids": (),
        "confirmed": True,
        "consistent": True,
        "evidence": 2.5,
    }

    def run(level=0.15, support=0.9, **kwargs):
        return combine(
            [],
            {"image_pairs": [pair]},
            level,
            [{"point": (0.41, 0.41), "support": support}],
            1.5,
            **kwargs,
        )

    assert not run(protect_pairs=False)
    assert run()[0]["image_ids"] == (1, 3)
    assert not run(level=0.25) and not run(support=0.3)
    pair["consistent"] = False
    assert not run()
