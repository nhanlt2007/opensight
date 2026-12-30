"""Invariants of the optional two-grade guard."""

import pytest
from opensight._core import Forest
from opensight.anticipation import Anticipate, intercept, native_model, reconnect
from opensight.participants import ImageTracks, rank
from opensight.selective import _model
from opensight.vision import Detection


def test_native_equivalence():
    model = native_model()
    for i in range(-5, 6):
        values = [((k * 17 + i) % 13 - 5) * 0.3 for k in range(55)]
        assert model.score(values) == rank(_model(), values)
    with pytest.raises(ValueError):
        model.score([])
    with pytest.raises(ValueError):
        Forest(0.0, [[(0, 1.0, 0, 0, 0.0)]])


def tracked():
    tracks = ImageTracks()
    for t in [0.0, 0.1]:
        tracks.update(t, [("car", 0.4, 0.2, 0.3, 0.4, 0.5)])
    return tracks


def test_reconnect_history_expires():
    tracker = tracked()
    visible = {}
    rows = []
    weak = [Detection("car", 0.1, (21, 30, 41, 50))]
    assert reconnect(0.2, weak, (100, 100), tracker, visible, rows) == {1}
    assert visible == {1: 0} and rows[0][2:] == (0.21, 0.3, 0.41, 0.5)
    assert len(tracker.history[1]) == 2
    assert not reconnect(0.4, weak, (100, 100), tracker, {}, [])
    assert not reconnect(0.2, weak, (100, 100), tracker, {1: 0}, [])
    assert not reconnect(0.2, weak, (100, 100), tracker, {}, rows)
    assert not reconnect(0.2, weak, (100, 100), ImageTracks(), {}, [])


def test_ambiguous_association_abstains():
    tracker = tracked()
    weak = [Detection("car", 0.1, (20, 30, 40, 50))]
    assert not reconnect(0.2, weak * 2, (100, 100), tracker, {}, [])
    tracker.history[2] = tracker.history[1].copy()
    assert not reconnect(0.2, weak, (100, 100), tracker, {}, [])


def test_weak_detection_does_not_enter_metric_input():
    pytest.importorskip("cv2")
    import numpy as np
    from opensight.pipeline import Keyframes

    weak = Detection("car", 0.12, (20, 30, 40, 50))
    strong = Detection("truck", 0.6, (60, 50, 90, 85))

    class Detector:
        threshold = 0.16

        def _detect(self, frame, threshold):
            assert threshold == 0.06
            return [strong, weak, Detection("dog", 0.1, (3, 4, 8, 9))]

    flow = Keyframes(Detector())
    flow.recover_weak = True
    assert flow(np.zeros((100, 100, 3), dtype=np.uint8)) == [strong]
    assert flow.weak == [weak]


@pytest.fixture
def pair(monkeypatch):
    v = [0.0] * 55
    v[:6] = [1.0, 1.0, 0.6, 0.4, 0.2, 0.5]
    v[11], v[21], v[22], v[25], v[28], v[31], v[53], v[54] = 0.6, 3, 0.2, 2.0, 0.7, 1.0, 0.7, 2
    p = {"image_ids": (2, 4), "bridged_ids": (), "point": (0.4, 0.6)}
    monkeypatch.setattr("opensight.recovery.Paths.step", lambda self, t, d: [(p, v)])
    return p, v


def scene(active=True):
    return {
        "camera_shift": 0,
        "circulating": active,
        "circulation_margin": 1.0,
        "image_tracks": [],
        "image_pairs": [],
        "background_activity": 0,
        "approaches": [],
    }


def policy(only=False):
    m = Anticipate(only)
    m.model = Forest(2.0, [[(0, 0.0, -1, -1, 0.0)]])
    return m


def test_upgrade_bypasses_early_cooldown(pair):
    m = policy()
    d = scene()
    assert m.step(0, d, [], 1.5)[0]["alert_grade"] == "early"
    assert d["anticipate"] and "junction" not in d
    assert m.step(0.1, d, [], 1.5)[0]["alert_grade"] == "verified"
    m = policy(True)
    assert not m.step(0, d, [], 1.5)
    assert m.step(0.1, d, [], 1.5)[0]["alert_grade"] == "verified"


def test_refractory_per_unordered_pair_and_reset(pair):
    p, v = pair
    v[21] = 1
    m = policy()
    assert m.step(0, scene(), [], 1.5)
    p["image_ids"] = (4, 2)
    assert not m.step(0.1, scene(), [], 1.5)
    p["image_ids"] = (2, 3)
    assert m.step(0.2, scene(), [], 1.5)
    assert m.step(0.3, scene(), [], 1.5, reset=True)
    assert m.step(0.1, scene(), [], 1.5)


def test_intercept_requires_direct_evidence(pair):
    p, v = pair
    assert intercept(v, 0)
    assert not intercept(v, 1.0)
    assert policy().step(0, scene(False), [], 1.5)[0]["intercept"]
    assert not policy(True).step(0, scene(False), [], 1.5)
    p["bridged_ids"] = (4,)
    assert not policy().step(0, scene(False), [], 1.5)
    v[4] = 0.99
    assert not intercept(v, 0)


@pytest.mark.parametrize(
    "flags",
    [
        ["--anticipate", "--junction"],
        ["--anticipate", "--dashcam"],
        ["--verified-only"],
        ["--anticipate", "--selective"],
    ],
)
def test_cli_incompatible(flags, capsys):
    pytest.importorskip("cv2")
    from opensight.guard import main

    with pytest.raises(SystemExit):
        main(["guard", "--source", "unused", *flags])
    assert "--anticipate" in capsys.readouterr().err
